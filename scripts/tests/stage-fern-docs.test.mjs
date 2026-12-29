import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { parse } from "yaml";

import {
  contentRoot,
  inlineSpecs,
  parseArguments,
  refVersions,
  rewriteDocsConfig,
  rewriteVersionConfig,
  stageFernDocs,
  versionLibrary,
} from "../stage-fern-docs.mjs";

const lfsPointer = "version https://git-lfs.github.com/spec/v1\noid sha256:" + "0".repeat(64) + "\nsize 1\n";
const snapshotDocsConfig = `libraries:
  sdk:
    input:
      git: https://example.com/repo.git
      ref: v1
    output:
      path: ../docs/_static/sdk
versions:
  - display-name: Latest
    path: ../docs/index.yml
    slug: latest
`;
const snapshotGenerators = `api:
  specs:
    - openapi: ./openapi.yml
      overlays: ./openapi-overlay.yml
      settings:
        respect-parameter-content: true
        example-generation:
          request:
            max-depth: 0
`;
const snapshotNavigation = `navigation:
  - page: Home
    path: index.mdx
  - library: sdk
  - api: API Server
`;
const mainDocsConfig = `libraries:
  sdk:
    input:
      git: https://example.com/repo.git
    output:
      path: ../docs/_static/sdk
versions:
  - display-name: Latest
    path: ../docs/index.yml
    slug: latest
  # Snapshot tags are permanent.
  - display-name: v1
    ref: fern-docs-snapshot-v1
    slug: v1
`;
const fakeHook = `#!/bin/sh
[ "$FERN_REF_SDK_HOOK" = "1" ] || exit 0
mkdir -p docs/_static/sdk
printf 'generated %s\\n' "$2" > docs/_static/sdk/page.mdx
printf 'openapi: 3.1.0\\n' > fern/openapi.yml
`;

test("the output directory is the only argument", () => {
  assert.equal(parseArguments(["staged"]), path.resolve("staged"));
  for (const args of [[], [""], ["one", "two"]]) {
    assert.throws(() => parseArguments(args), /Usage/);
  }
});

test("ref versions need a plain slug", () => {
  const versions = [
    { path: "../docs/index.yml", slug: "latest" },
    { ref: "fern-docs-snapshot-v1", slug: "v1.0" },
  ];
  assert.deepEqual(refVersions({ versions }), [{ ref: "fern-docs-snapshot-v1", slug: "v1.0" }]);
  for (const slug of ["../v1", "v1/x", ".hidden", undefined]) {
    assert.throws(() => refVersions({ versions: [{ ref: "tag", slug }] }), /plain slug/);
  }
});

test("a ref's content root is its default, or else its first, path version", () => {
  const first = { path: "../docs/first.yml" };
  const chosen = { path: "../docs/default.yml", default: true };
  const nested = { ref: "older", path: "../docs/ignored.yml" };
  assert.equal(contentRoot({ versions: [nested, first, chosen] }), "../docs/default.yml");
  assert.equal(contentRoot({ versions: [nested, first] }), "../docs/first.yml");
  assert.throws(() => contentRoot({ navigation: [] }), /without a path version/);
});

test("generators.yml specs become inline specs without the settings they cannot carry", () => {
  const relocate = (file) => `../fern/${path.basename(file)}`;
  assert.deepEqual(inlineSpecs(parse(snapshotGenerators), relocate), {
    specs: [
      {
        type: "openapi",
        path: "../fern/openapi.yml",
        overlays: "../fern/openapi-overlay.yml",
        settings: { "respect-parameter-content": true },
      },
    ],
    droppedSettings: ["example-generation"],
  });
  assert.deepEqual(inlineSpecs({}, relocate), { specs: [], droppedSettings: [] });
  assert.throws(() => inlineSpecs({ api: { specs: [] }, groups: {} }, relocate), /more than api.specs: groups/);
  assert.throws(() => inlineSpecs({ api: { specs: [{ openapi: "a.yml", overrides: "b.yml" }] } }, relocate), /overrides/);
});

test("version files alias their libraries and inline the ref's API specs", () => {
  const specs = [{ type: "openapi", path: "../fern/openapi.yml" }];
  const text = `${snapshotNavigation}  - library: sdk
    title: Python SDK
  - api: Gateway
    specs:
      - type: openapi
        path: ../fern/gateway.yml
`;
  const rewritten = rewriteVersionConfig(text, "v1", specs);
  assert.deepEqual(rewritten.libraries, ["sdk"]);
  assert.deepEqual(parse(rewritten.text).navigation, [
    { page: "Home", path: "index.mdx" },
    { library: "sdk--v1", title: "sdk" },
    { api: "API Server", specs },
    { library: "sdk--v1", title: "Python SDK" },
    { api: "Gateway", specs: [{ type: "openapi", path: "../fern/gateway.yml" }] },
  ]);
  assert.throws(() => rewriteVersionConfig(snapshotNavigation, "v1", []), /needs the ref's API workspace/);
  assert.throws(() => rewriteVersionConfig("navigation:\n  - api: A\n    api-name: a\n", "v1", specs), /API workspace/);
});

test("the main docs.yml turns ref versions into path versions with their library aliases", () => {
  const library = versionLibrary(parse(snapshotDocsConfig), "sdk", "v1", (file) => `../staged/${file}`);
  assert.deepEqual(library, [
    "sdk--v1",
    { input: { git: "https://example.com/repo.git", ref: "v1" }, output: { path: "../staged/../docs/_static/sdk" } },
  ]);
  assert.throws(() => versionLibrary({}, "sdk", "v1", String), /does not configure library sdk/);

  const text = rewriteDocsConfig(mainDocsConfig, [{ slug: "v1", versionPath: "../staged/index.yml", libraries: [library] }]);
  assert.match(text, /# Snapshot tags are permanent\./);
  const config = parse(text);
  assert.deepEqual(config.versions, [
    { "display-name": "Latest", path: "../docs/index.yml", slug: "latest" },
    { "display-name": "v1", slug: "v1", path: "../staged/index.yml" },
  ]);
  assert.deepEqual(Object.keys(config.libraries), ["sdk", "sdk--v1"]);
  assert.deepEqual(config.libraries.sdk, parse(mainDocsConfig).libraries.sdk);
});

test("staging checks every ref out with the repository hook and stages it as a path version", (t) => {
  const repo = fixtureRepository(t);
  const snapshot = commitSnapshot(repo, {
    "fern/docs.yml": snapshotDocsConfig,
    "fern/generators.yml": snapshotGenerators,
    "fern/openapi-overlay.yml": "overlay: 1.0.0\n",
    "docs/index.yml": snapshotNavigation,
    "docs/index.mdx": "# Snapshot\n",
    "examples/demo.py": "print('snapshot')\n",
  });
  git(repo, "tag", "fern-docs-snapshot-v1", snapshot);
  commitMain(repo, mainDocsConfig.replace(/(slug: v1\n)$/, `$1  - display-name: v0\n    ref: ${snapshot}\n    slug: v0\n`));
  const warnings = t.mock.method(console, "warn", () => {});
  t.mock.method(console, "log", () => {});

  const output = path.join(temporaryDirectory(t), "staged");
  stageFernDocs(output, { repo });

  const docsConfig = parse(readFileSync(path.join(output, "fern/docs.yml"), "utf8"));
  assert.deepEqual(
    docsConfig.versions.map(({ ref, path: versionPath }) => [ref, versionPath]),
    [
      [undefined, "../docs/index.yml"],
      [undefined, "../fern-ref-versions/v1/docs/index.yml"],
      [undefined, "../fern-ref-versions/v0/docs/index.yml"],
    ],
  );
  for (const slug of ["v1", "v0"]) {
    assert.equal(docsConfig.libraries[`sdk--${slug}`].output.path, `../fern-ref-versions/${slug}/docs/_static/sdk`);
    const staged = path.join(output, "fern-ref-versions", slug);
    assert.equal(readFileSync(path.join(staged, "docs/_static/sdk/page.mdx"), "utf8"), `generated ${snapshot}\n`);
    assert.equal(readFileSync(path.join(staged, "examples/demo.py"), "utf8"), "print('snapshot')\n");
    assert.deepEqual(parse(readFileSync(path.join(staged, "docs/index.yml"), "utf8")).navigation.slice(1), [
      { library: `sdk--${slug}`, title: "sdk" },
      {
        api: "API Server",
        specs: [
          {
            type: "openapi",
            path: "../fern/openapi.yml",
            overlays: "../fern/openapi-overlay.yml",
            settings: { "respect-parameter-content": true },
          },
        ],
      },
    ]);
  }
  assert.equal(existsSync(path.join(output, "fern/openapi.yml")), false);
  assert.equal(readFileSync(path.join(output, "docs/index.mdx"), "utf8"), "# Main\n");
  assert.deepEqual(
    warnings.mock.calls.map((call) => call.arguments[0]),
    [
      "fern-docs-snapshot-v1: inline specs drop generators.yml settings example-generation",
      `${snapshot}: inline specs drop generators.yml settings example-generation`,
    ],
  );
  assert.equal(worktreeCount(repo), 1);
  assert.throws(() => stageFernDocs(output, { repo }), /must be empty/);
});

test("staging refuses a ref that holds Git LFS pointers and removes its worktree", (t) => {
  const repo = fixtureRepository(t);
  const snapshot = commitSnapshot(repo, {
    "fern/docs.yml": snapshotDocsConfig,
    "docs/index.yml": "navigation: []\n",
    "docs/large.bin": lfsPointer,
  });
  git(repo, "tag", "fern-docs-snapshot-v1", snapshot);
  commitMain(repo, mainDocsConfig);

  const output = path.join(temporaryDirectory(t), "staged");
  assert.throws(() => stageFernDocs(output, { repo }), /holds Git LFS pointers/);
  assert.equal(worktreeCount(repo), 1);
});

function temporaryDirectory(t) {
  const directory = mkdtempSync(path.join(os.tmpdir(), "stage-fern-docs-test-"));
  t.after(() => rmSync(directory, { force: true, recursive: true }));
  return directory;
}

function writeFile(root, relativePath, contents) {
  const filePath = path.join(root, relativePath);
  mkdirSync(path.dirname(filePath), { recursive: true });
  writeFileSync(filePath, contents);
}

function git(repo, ...args) {
  return execFileSync("git", args, { cwd: repo, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
}

function fixtureRepository(t) {
  const repo = temporaryDirectory(t);
  git(repo, "init", "--quiet");
  git(repo, "config", "user.name", "Fern Test");
  git(repo, "config", "user.email", "fern-test@example.com");
  git(repo, "config", "commit.gpgsign", "false");
  git(repo, "config", "tag.gpgsign", "false");
  writeFile(repo, "scripts/fern-ref-sdk-hooks/post-checkout", fakeHook);
  chmodSync(path.join(repo, "scripts/fern-ref-sdk-hooks/post-checkout"), 0o755);
  return repo;
}

function commitSnapshot(repo, files) {
  for (const [relativePath, contents] of Object.entries({ "fern/fern.config.json": "{}\n", ...files })) {
    writeFile(repo, relativePath, contents);
  }
  git(repo, "add", "--all");
  git(repo, "commit", "--quiet", "-m", "snapshot");
  return git(repo, "rev-parse", "HEAD");
}

function commitMain(repo, docsConfig) {
  rmSync(path.join(repo, "docs"), { recursive: true, force: true });
  rmSync(path.join(repo, "examples"), { recursive: true, force: true });
  rmSync(path.join(repo, "fern/generators.yml"), { force: true });
  writeFile(repo, "fern/fern.config.json", JSON.stringify({ organization: "test", version: "0.0.0" }));
  writeFile(repo, "fern/docs.yml", docsConfig);
  writeFile(repo, "docs/index.yml", "navigation:\n  - page: Home\n    path: index.mdx\n");
  writeFile(repo, "docs/index.mdx", "# Main\n");
  git(repo, "add", "--all");
  git(repo, "commit", "--quiet", "-m", "main");
}

function worktreeCount(repo) {
  return git(repo, "worktree", "list", "--porcelain").split("\n").filter((line) => line.startsWith("worktree ")).length;
}
