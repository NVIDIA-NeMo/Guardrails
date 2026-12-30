import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { parse } from "yaml";

const repository = "NVIDIA-NeMo/Guardrails";
const headSha = "a".repeat(40);
const runId = "52268473145";
const prNumber = "2730";
const workflow = parse(readFileSync(new URL("../../.github/workflows/docs-preview.yaml", import.meta.url), "utf8"));
const verifySteps = workflow.jobs.verify.steps;
// Answer `gh api <endpoint>` from GH_ANSWERS and record each call.
const fakeGh = `#!${process.execPath}
const fs = require("node:fs");
fs.appendFileSync(process.env.GH_CALLS, process.argv.slice(2).join(" ") + "\\n");
const endpoint = process.argv.slice(2).find((arg) => arg.startsWith("repos/"));
const answer = JSON.parse(process.env.GH_ANSWERS)[endpoint];
if (answer === undefined) {
  console.error("gh: Not Found (HTTP 404)");
  process.exit(1);
}
process.stdout.write(JSON.stringify(answer));
`;

function buildRun(changes = {}) {
  return {
    path: ".github/workflows/docs-build.yaml",
    event: "pull_request",
    status: "completed",
    conclusion: "success",
    head_sha: headSha,
    repository: { full_name: repository },
    head_repository: { full_name: repository },
    ...changes,
  };
}

function pullRequest(changes = {}) {
  return {
    number: Number(prNumber),
    state: "open",
    head: { sha: headSha, repo: { full_name: repository } },
    base: { ref: "develop", repo: { full_name: repository } },
    ...changes,
  };
}

function runStep(t, step, { env = {}, run = buildRun(), pr = pullRequest(), answers = {} } = {}) {
  const root = mkdtempSync(path.join(os.tmpdir(), "docs-preview-workflow-test-"));
  t.after(() => rmSync(root, { force: true, recursive: true }));
  writeFileSync(path.join(root, "gh"), fakeGh);
  chmodSync(path.join(root, "gh"), 0o755);
  for (const name of ["output", "calls"]) writeFileSync(path.join(root, name), "");
  const result = spawnSync("bash", ["-e", "-c", step.run], {
    encoding: "utf8",
    env: {
      ...process.env,
      PATH: `${root}${path.delimiter}${process.env.PATH}`,
      GITHUB_REPOSITORY: repository,
      GITHUB_OUTPUT: path.join(root, "output"),
      GH_CALLS: path.join(root, "calls"),
      GH_ANSWERS: JSON.stringify({
        [`repos/${repository}/actions/runs/${runId}`]: run,
        [`repos/${repository}/pulls/${prNumber}`]: pr,
        ...answers,
      }),
      RUN_ID: runId,
      PR_NUMBER: prNumber,
      HEAD_SHA: headSha,
      ...env,
    },
  });
  return {
    status: result.status,
    log: result.stdout + result.stderr,
    output: readFileSync(path.join(root, "output"), "utf8"),
    calls: readFileSync(path.join(root, "calls"), "utf8"),
  };
}

test("only jobs that need a permission hold it, and only the preview job can mint an OIDC token", () => {
  assert.deepEqual(Object.keys(workflow.on), ["workflow_dispatch"]);
  assert.deepEqual(Object.keys(workflow.on.workflow_dispatch.inputs), ["run_id", "pr_number", "sha"]);
  assert.deepEqual(workflow.permissions, {});
  assert.deepEqual(workflow.jobs.verify.permissions, { actions: "read", "pull-requests": "read" });
  assert.deepEqual(workflow.jobs.preview.permissions, {
    actions: "read",
    "id-token": "write",
    issues: "write",
    "pull-requests": "write",
  });
  assert.deepEqual(workflow.jobs.report.permissions, { statuses: "write" });
  assert.equal(workflow.jobs.preview.needs, "verify");
  const download = workflow.jobs.preview.steps[0];
  assert.equal(download.with.name, "fern-preview-tree");
  assert.equal(download.with["run-id"], "${{ inputs.run_id }}");
  assert.ok(!JSON.stringify(workflow.jobs).includes("actions/checkout"));
});

for (const [name, value] of [
  ["RUN_ID", "0"],
  ["RUN_ID", "1 2"],
  ["PR_NUMBER", "0"],
  ["PR_NUMBER", "1;ls"],
  ["HEAD_SHA", "A".repeat(40)],
  ["HEAD_SHA", "a".repeat(39)],
]) {
  test(`dispatch input ${name}=${JSON.stringify(value)} is refused before any API call`, (t) => {
    const { status, calls } = runStep(t, verifySteps[0], { env: { [name]: value } });
    assert.notEqual(status, 0);
    assert.equal(calls, "");
  });
}

test("a successful same-repository docs-build pull request run of the commit is verified", (t) => {
  const { status, output, log } = runStep(t, verifySteps[1]);
  assert.equal(status, 0, log);
  assert.equal(output, "verified=true\n");
});

for (const [label, changes] of [
  ["another workflow", { path: ".github/workflows/lint.yml" }],
  ["a push run", { event: "push" }],
  ["a failed run", { conclusion: "failure" }],
  ["a run in progress", { status: "in_progress", conclusion: null }],
  ["a fork run", { head_repository: { full_name: "someone/Guardrails" } }],
  ["a run of another commit", { head_sha: "b".repeat(40) }],
]) {
  test(`${label} is not verified`, (t) => {
    const { status, output, log } = runStep(t, verifySteps[1], { run: buildRun(changes) });
    assert.notEqual(status, 0);
    assert.equal(output, "");
    assert.match(log, /is not a successful docs-build pull request run/);
  });
}

test("an open same-repository pull request into develop at the commit is verified", (t) => {
  const { status, log } = runStep(t, verifySteps[2]);
  assert.equal(status, 0, log);
});

for (const [label, changes] of [
  ["a closed pull request", { state: "closed" }],
  ["a pull request whose head moved on", { head: { sha: "b".repeat(40), repo: { full_name: repository } } }],
  ["a fork pull request", { head: { sha: headSha, repo: { full_name: "someone/Guardrails" } } }],
  ["a pull request into main", { base: { ref: "main", repo: { full_name: repository } } }],
]) {
  test(`${label} is not verified`, (t) => {
    const { status, log } = runStep(t, verifySteps[2], { pr: pullRequest(changes) });
    assert.notEqual(status, 0);
    assert.match(log, /is not an open same-repository pull request into develop/);
  });
}

test("the report runs only for a verified run and posts the preview result on its commit", (t) => {
  const report = workflow.jobs.report;
  assert.deepEqual(report.needs, ["verify", "preview"]);
  assert.equal(report.if, "always() && needs.verify.outputs.run-verified == 'true'");
  assert.equal(workflow.jobs.verify.outputs["run-verified"], "${{ steps.run.outputs.verified }}");
  const [step] = report.steps;
  assert.equal(step.env.CONTEXT, "${{ github.workflow }}");
  assert.equal(workflow.name, "Preview Fern Docs");
  const { status, calls, log } = runStep(t, step, {
    env: {
      STATE: "failure",
      CONTEXT: "Preview Fern Docs",
      GITHUB_SERVER_URL: "https://github.com",
      GITHUB_RUN_ID: "42",
    },
    answers: { [`repos/${repository}/statuses/${headSha}`]: {} },
  });
  assert.equal(status, 0, log);
  assert.equal(
    calls,
    `api --silent repos/${repository}/statuses/${headSha} -f state=failure -f context=Preview Fern Docs ` +
      `-f target_url=https://github.com/${repository}/actions/runs/42\n`,
  );
});
