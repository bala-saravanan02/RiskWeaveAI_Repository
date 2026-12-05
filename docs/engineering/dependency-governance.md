# Dependency Governance Standard

**Project:** RiskWeave AI  
**Status:** Approved  
**Scope:** All five independently managed services  
**Language:** Python 3.13  
**Dependency Manager:** uv

## 1. Purpose

Establish consistent dependency-management practices across RiskWeave AI while preserving independent dependency ownership for each service.

## 2. Dependency Ownership

Each service MUST independently maintain:

- `pyproject.toml` — direct dependency declarations and project metadata.
- `uv.lock` — exact resolved dependency graph.
- Its own production, development and testing dependency definitions.

Services MUST NOT depend on another service's installed environment or implicitly share runtime dependencies.

## 3. Direct Dependency Management

- Every direct dependency MUST be explicitly declared in the owning service's `pyproject.toml`.
- Dependency constraints MUST use deliberate, compatible version ranges.
- Unbounded dependency declarations SHOULD be avoided.
- Dependencies MUST have a documented technical purpose.
- Unused and redundant dependencies MUST be removed.

## 4. Transitive Dependency Management

- Transitive dependencies MUST be resolved through uv.
- The generated `uv.lock` MUST be committed to version control.
- Lockfiles MUST NOT be manually edited.
- Lockfile regeneration MUST follow a controlled dependency-update process.

## 5. Dependency Classification

Dependencies MUST be classified according to their operational purpose.

| Category | Declaration |
|---|---|
| Production | `[project].dependencies` |
| Development | `[dependency-groups].dev` |
| Testing | `[dependency-groups].test` |
| Linting and formatting | `[dependency-groups].lint` |
| Type checking | `[dependency-groups].typecheck` |

Only groups required by the relevant workflow SHOULD be installed.

Production deployments MUST NOT install development-only or testing dependencies.

## 6. Lockfile Governance

- Every service MUST maintain its own `uv.lock`.
- Lockfiles MUST remain synchronized with their corresponding project manifests.
- CI MUST validate lockfile consistency.
- CI and deployment workflows MUST use locked dependency installation.
- Unexpected lockfile changes MUST cause validation failure.
- Lockfile updates MUST be reviewed through pull requests.

## 7. Dependency Update Policy

Every dependency update MUST undergo:

1. Compatibility assessment.
2. Security vulnerability assessment.
3. Relevant unit and integration testing.
4. Lockfile consistency validation.
5. Review of transitive dependency changes.
6. Documentation updates when architectural or operational behaviour changes.

Uncontrolled automatic dependency upgrades MUST NOT enter protected branches.

## 8. Security and Vulnerability Management

All direct and transitive dependencies MUST undergo vulnerability assessment.

### 8.1 Scanning Requirements

- Dependency vulnerability scans MUST cover direct and transitive dependencies.
- Scans MUST run during pull-request validation and on scheduled intervals.
- Dependency updates MUST trigger vulnerability reassessment.
- Scan results MUST be retained as CI artifacts or equivalent auditable records.

### 8.2 Vulnerability Classification

Findings MUST be assessed using:
- Severity.
- Exploitability.
- Actual service exposure.
- Availability of security fixes.
- Potential impact on confidentiality, integrity and availability.

### 8.3 Enforcement Policy

| Severity | Required action |
|---|---|
| Critical | Block CI; immediate triage and remediation |
| High | Remediate before merge or deployment; exceptions require documented risk acceptance |
| Medium | Prioritized remediation with tracked ownership and deadline |
| Low | Track and address through routine maintenance |

### 8.4 Remediation

- Prefer patched dependency versions.
- Review transitive dependency impact before upgrades.
- Regenerate and validate the affected service lockfile.
- Execute relevant unit, integration and security tests.
- Document accepted risks, justification, owner and review date.

### 8.5 Tooling

The vulnerability scanning implementation will be selected separately during CI and security foundation implementation.

Until automated scanning is integrated, this policy is an approved requirement, not an enforced control.

## 9. Reproducible Installation

Each service MUST maintain:

- An explicitly declared Python runtime constraint.
- A service-specific `.python-version`.
- A committed `uv.lock`.
- Documented installation and synchronization procedures.

Reproducibility MUST also account for operating-system dependencies, CPU architecture, native libraries, container base images and external build inputs.

## 10. Prohibited Practices

The following are prohibited:

- Shared dependency manifests across independently managed services.
- Manually modifying generated lockfiles.
- Installing production dependencies without lockfile enforcement.
- Undeclared runtime dependencies.
- Committing virtual environments.
- Introducing dependencies without a justified technical requirement.
- Unreviewed dependency updates on protected branches.

## 11. Governance and Enforcement

This standard is centrally maintained under `docs/engineering/`.

Each service owns its dependency declarations and lockfile.

Repository-level CI policies enforce the standard through dependency validation, security assessment and reproducible installation checks.

Changes to this standard require architectural review and approval through the repository's pull-request workflow.

## 12. Scope of Enforcement

This document establishes the approved policy.

Automated enforcement will be implemented incrementally through the engineering foundation and CI workflows. A documented requirement MUST NOT be considered automatically enforced until its corresponding validation mechanism exists.