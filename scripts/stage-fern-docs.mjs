#!/usr/bin/env node

/**
 * Stage a self-contained Fern docs tree in which every Git-ref docs version is a path version.
 *
 * Fern builds a `versions[].ref` entry of `fern/docs.yml` from a temporary `git worktree` of the
 * ref, where the repository's post-checkout hook generates that snapshot's OpenAPI files and SDK
 * reference. The shared Fern docs service runs Fern without Git or that hook, so this script checks
 * each ref out the same way, copies it to `fern-ref-versions/<slug>/` and rewrites the entry as
 * `path:`. Two parts of a ref version resolve from the ref instead of the main project, so the
 * rewrite carries them over:
 *
 * - `library:` sections read the ref's `libraries` config, so each one gets a per-version library
 *   entry whose output path points at the snapshot's generated reference.
 * - `api:` sections without `specs:` load the ref's `fern/generators.yml`, so each one gets the
 *   equivalent inline `specs:`. Inline specs accept only some generators.yml settings; the script
 *   drops the others and names them in its log.
 *
 * Usage: stage-fern-docs.mjs <empty output directory>
 */

import { execFileSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parse, parseDocument, visit } from "yaml";

import { createFernRefSdkEnvironment } from "./fern-ref-sdk-environment.mjs";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const stagedDirectories = ["fern", "docs", "examples"];
const versionsDirectory = "fern-ref-versions";
const skippedEntries = new Set([".git", ".venv", "node_modules", ".fern-cache", ".fern"]);
// The generators.yml settings that Fern 5.223.1 also accepts on an inline docs.yml spec.
const inlineSpecSettings = new Set([
  "type-dates-as-strings",
  "use-bytes-for-binary-response",
  "respect-parameter-content",
  "respect-operation-id-word-boundaries",
  "infer-forward-compatible",
  "preserve-one-of-in-all-of",
  "any-of-sibling-properties-as-object",
  "error-responses",
]);
const generatorsSpecKeys = new Set(["openapi", "overlays", "settings"]);
const lfsPointerPattern = "^version https://git-lfs.github.com/spec/v1$";
const slugPattern = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;

/**
 * Read the output directory from the command line.
 *
 * @param {string[]} args Arguments after the script name.
 * @returns {string} The absolute output directory.
 */
export function parseArguments(args) {
  if (args.length !== 1 || !args[0]) {
    throw new Error("Usage: stage-fern-docs.mjs <empty output directory>");
  }
  return path.resolve(args[0]);
}

/**
 * List the Git-ref versions of a docs.yml.
 *
 * @param {object} docsConfig The parsed `fern/docs.yml`.
 * @returns {{ref: string, slug: string}[]} Each ref version's ref and slug.
 */
export function refVersions(docsConfig) {
  return (docsConfig.versions ?? [])
    .filter((version) => version.ref != null)
    .map(({ ref, slug }) => {
      if (typeof slug !== "string" || !slugPattern.test(slug)) {
        throw new Error(`Docs version ${ref} needs a plain slug, got ${slug}`);
      }
      return { ref, slug };
    });
}

/**
 * Find a ref's content root the way Fern does: its default, or else its first, path version.
 *
 * @param {object} docsConfig The ref's parsed `fern/docs.yml`.
 * @returns {string} The version file, relative to the ref's Fern folder.
 */
export function contentRoot(docsConfig) {
  const pathVersions = (docsConfig.versions ?? []).filter((version) => version.ref == null && version.path != null);
  const chosen = pathVersions.find((version) => version.default === true) ?? pathVersions[0];
  if (!chosen) {
    throw new Error("A ref's docs.yml without a path version is not supported");
  }
  return chosen.path;
}

/**
 * Turn a ref's generators.yml API specs into inline docs.yml specs.
 *
 * @param {object} generators The ref's parsed `fern/generators.yml`.
 * @param {(file: string) => string} relocate Maps a generators.yml path to a version-file path.
 * @returns {{specs: object[], droppedSettings: string[]}} The inline specs and the settings that
 *   inline specs cannot carry.
 */
export function inlineSpecs(generators, relocate) {
  const extraKeys = [
    ...Object.keys(generators ?? {}).filter((key) => key !== "api"),
    ...Object.keys(generators?.api ?? {}).filter((key) => key !== "specs"),
  ];
  if (extraKeys.length > 0) {
    throw new Error(`generators.yml holds more than api.specs: ${extraKeys.join(", ")}`);
  }
  const droppedSettings = new Set();
  const specs = (generators?.api?.specs ?? []).map((spec) => {
    const unsupportedKeys = Object.keys(spec).filter((key) => !generatorsSpecKeys.has(key));
    if (!spec.openapi || unsupportedKeys.length > 0) {
      throw new Error(`Unsupported generators.yml spec keys: ${unsupportedKeys.join(", ") || "no openapi"}`);
    }
    const inline = { type: "openapi", path: relocate(spec.openapi) };
    if (spec.overlays) inline.overlays = relocate(spec.overlays);
    const settings = Object.entries(spec.settings ?? {});
    const keptSettings = settings.filter(([key]) => inlineSpecSettings.has(key));
    for (const [key] of settings) {
      if (!inlineSpecSettings.has(key)) droppedSettings.add(key);
    }
    if (keptSettings.length > 0) inline.settings = Object.fromEntries(keptSettings);
    return inline;
  });
  return { specs, droppedSettings: [...droppedSettings] };
}

/**
 * Name the per-version alias of a library.
 *
 * @param {string} name The library name in the ref's docs.yml.
 * @param {string} slug The version slug.
 * @returns {string} The alias.
 */
export function libraryAlias(name, slug) {
  return `${name}--${slug}`;
}

/**
 * Rewrite a ref's version file so its library and API sections resolve like the ref version.
 *
 * @param {string} text The version file.
 * @param {string} slug The version slug.
 * @param {object[]} specs The ref's inline API specs.
 * @returns {{text: string, libraries: string[]}} The rewritten file and the libraries it uses.
 */
export function rewriteVersionConfig(text, slug, specs) {
  const document = parseDocument(text);
  const libraries = new Set();
  visit(document, {
    Map(_, node) {
      if (node.has("library")) {
        const name = node.get("library");
        libraries.add(name);
        if (!node.has("title")) node.set("title", name);
        node.set("library", libraryAlias(name, slug));
      }
      if (node.has("api") && !node.has("specs")) {
        if (node.has("api-name") || specs.length === 0) {
          throw new Error(`API section ${node.get("api")} of ${slug} needs the ref's API workspace`);
        }
        node.set("specs", document.createNode(specs));
      }
    },
  });
  return { text: document.toString({ lineWidth: 0 }), libraries: [...libraries] };
}

/**
 * Copy a ref's library config under its alias, pointing its output at the staged snapshot.
 *
 * @param {object} refDocsConfig The ref's parsed `fern/docs.yml`.
 * @param {string} name The library name.
 * @param {string} slug The version slug.
 * @param {(file: string) => string} relocate Maps a ref docs.yml path to a main docs.yml path.
 * @returns {[string, object]} The alias and its library config.
 */
export function versionLibrary(refDocsConfig, name, slug, relocate) {
  const library = refDocsConfig.libraries?.[name];
  if (typeof library?.output?.path !== "string") {
    throw new Error(`The ${slug} docs.yml does not configure library ${name}`);
  }
  return [libraryAlias(name, slug), { ...library, output: { ...library.output, path: relocate(library.output.path) } }];
}

/**
 * Rewrite the main docs.yml so each ref version is a path version with its library aliases.
 *
 * @param {string} text The main `fern/docs.yml`.
 * @param {{slug: string, versionPath: string, libraries: [string, object][]}[]} stagedVersions The
 *   staged ref versions.
 * @returns {string} The rewritten docs.yml.
 */
export function rewriteDocsConfig(text, stagedVersions) {
  const document = parseDocument(text);
  const bySlug = new Map(stagedVersions.map((version) => [version.slug, version]));
  for (const item of document.get("versions").items) {
    if (!item.has("ref")) continue;
    const { versionPath, libraries } = bySlug.get(item.get("slug"));
    for (const [alias, library] of libraries) {
      document.setIn(["libraries", alias], document.createNode(library));
    }
    item.delete("ref");
    item.set("path", versionPath);
  }
  return document.toString({ lineWidth: 0 });
}

/**
 * Run git and return its trimmed stdout.
 *
 * @param {string[]} args Git arguments.
 * @param {string} cwd Working directory.
 * @returns {string} Trimmed stdout.
 */
function git(args, cwd) {
  return execFileSync("git", args, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "inherit"] }).trim();
}

/**
 * Return the commit a ref names locally, or null.
 *
 * @param {string} repo Repository root.
 * @param {string} ref A ref, tag or commit.
 * @returns {string|null} The commit.
 */
function localCommit(repo, ref) {
  try {
    return git(["rev-parse", "--verify", "--quiet", "--end-of-options", `${ref}^{commit}`], repo) || null;
  } catch {
    return null;
  }
}

/**
 * Return the commit of a ref fetched from origin, or null.
 *
 * @param {string} repo Repository root.
 * @param {string} ref A ref, tag or commit.
 * @returns {string|null} The commit.
 */
function fetchedCommit(repo, ref) {
  try {
    git(["fetch", "origin", "--end-of-options", ref], repo);
    return localCommit(repo, "FETCH_HEAD");
  } catch {
    return null;
  }
}

/**
 * Resolve a docs version ref in Fern's order: a full SHA or an existing local tag resolves locally
 * first, anything else is fetched from origin first.
 *
 * @param {string} repo Repository root.
 * @param {string} ref The `versions[].ref` value.
 * @returns {string} The commit.
 */
export function resolveRefCommit(repo, ref) {
  const local = () => localCommit(repo, ref) ?? localCommit(repo, `origin/${ref}`);
  const isLocalFirst = /^[0-9a-f]{40}$/i.test(ref) || localCommit(repo, `refs/tags/${ref}`) != null;
  const commit = isLocalFirst ? local() ?? fetchedCommit(repo, ref) : fetchedCommit(repo, ref) ?? local();
  if (!commit) {
    throw new Error(`Failed to resolve docs version ref ${ref}`);
  }
  return commit;
}

/**
 * Report whether a worktree holds Git LFS pointer files, which Fern would pull.
 *
 * @param {string} worktree The worktree.
 * @returns {boolean} Whether any tracked text file is an LFS pointer.
 */
function holdsLfsPointers(worktree) {
  try {
    execFileSync("git", ["grep", "-l", "-I", "-e", lfsPointerPattern, "--", "."], { cwd: worktree, stdio: "ignore" });
    return true;
  } catch (error) {
    if (error.status === 1) return false;
    throw error;
  }
}

/**
 * Copy the staged directories of a tree, skipping VCS, virtualenv, module and cache folders.
 *
 * @param {string} source Tree root.
 * @param {string} destination Destination root.
 */
function copyStagedDirectories(source, destination) {
  for (const name of stagedDirectories) {
    const from = path.join(source, name);
    if (!existsSync(from)) continue;
    cpSync(from, path.join(destination, name), {
      recursive: true,
      filter: (entry) => !skippedEntries.has(path.basename(entry)),
    });
  }
}

/**
 * Check a ref out the way Fern does, so the post-checkout hook generates its references, and copy
 * the result into the staged tree.
 *
 * @param {string} repo Repository root.
 * @param {string} commit The ref's commit.
 * @param {string} target Where the snapshot is staged.
 * @param {NodeJS.ProcessEnv} hookEnvironment Environment that enables the repository's hook.
 */
function materializeRef(repo, commit, target, hookEnvironment) {
  const worktree = mkdtempSync(path.join(os.tmpdir(), "fern-ref-"));
  try {
    execFileSync("git", ["worktree", "add", "--detach", "--force", worktree, commit], {
      cwd: repo,
      env: hookEnvironment,
      stdio: "inherit",
    });
    if (holdsLfsPointers(worktree)) {
      throw new Error(`Docs version commit ${commit} holds Git LFS pointers`);
    }
    copyStagedDirectories(worktree, target);
  } finally {
    rmSync(worktree, { recursive: true, force: true });
    git(["worktree", "prune"], repo);
  }
}

/**
 * Rewrite a staged snapshot's version file and return its main docs.yml entry data.
 *
 * @param {string} mainFern The staged main Fern folder.
 * @param {string} refFern The staged snapshot's Fern folder.
 * @param {string} slug The version slug.
 * @returns {{versionPath: string, libraries: [string, object][], droppedSettings: string[]}} The
 *   new `path:`, the library aliases to add, and the generators.yml settings left out.
 */
function rewriteStagedVersion(mainFern, refFern, slug) {
  const refDocsConfig = parse(readFileSync(path.join(refFern, "docs.yml"), "utf8"));
  const generatorsPath = path.join(refFern, "generators.yml");
  const generators = existsSync(generatorsPath) ? parse(readFileSync(generatorsPath, "utf8")) : {};
  const versionFile = path.resolve(refFern, contentRoot(refDocsConfig));
  const fromVersionFile = (file) => path.relative(path.dirname(versionFile), path.resolve(refFern, file));
  const fromMainFern = (file) => path.relative(mainFern, path.resolve(refFern, file));
  const { specs, droppedSettings } = inlineSpecs(generators, fromVersionFile);
  const { text, libraries } = rewriteVersionConfig(readFileSync(versionFile, "utf8"), slug, specs);
  writeFileSync(versionFile, text);
  return {
    versionPath: fromMainFern(versionFile),
    libraries: libraries.map((name) => versionLibrary(refDocsConfig, name, slug, fromMainFern)),
    droppedSettings,
  };
}

/**
 * Stage the docs tree of a checkout into an empty directory, with every ref version as a path version.
 *
 * @param {string} output The output directory; it must be missing or empty.
 * @param {{repo?: string, hookEnvironment?: NodeJS.ProcessEnv}} [options] The checkout to stage and
 *   the environment that enables its post-checkout hook.
 */
export function stageFernDocs(output, { repo = repoRoot, hookEnvironment = createFernRefSdkEnvironment(repo) } = {}) {
  if (existsSync(output) && readdirSync(output).length > 0) {
    throw new Error(`Output directory ${output} must be empty`);
  }
  mkdirSync(output, { recursive: true });
  copyStagedDirectories(repo, output);
  const mainFern = path.join(output, "fern");
  const docsPath = path.join(mainFern, "docs.yml");
  const docsText = readFileSync(docsPath, "utf8");
  const stagedVersions = refVersions(parse(docsText)).map(({ ref, slug }) => {
    const commit = resolveRefCommit(repo, ref);
    const target = path.join(output, versionsDirectory, slug);
    materializeRef(repo, commit, target, hookEnvironment);
    const staged = rewriteStagedVersion(mainFern, path.join(target, "fern"), slug);
    if (staged.droppedSettings.length > 0) {
      console.warn(`${ref}: inline specs drop generators.yml settings ${staged.droppedSettings.join(", ")}`);
    }
    console.log(`Staged ${ref} (${commit.slice(0, 12)}) as ${staged.versionPath}`);
    return { slug, ...staged };
  });
  writeFileSync(docsPath, rewriteDocsConfig(docsText, stagedVersions));
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  stageFernDocs(parseArguments(process.argv.slice(2)));
}
