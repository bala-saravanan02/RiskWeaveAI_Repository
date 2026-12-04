# Contributing to RiskWeave AI

Thank you for contributing to RiskWeave AI.

RiskWeave AI is an enterprise-oriented banking fraud detection and risk intelligence platform. Contributions must preserve its architectural integrity, security boundaries, service ownership, and engineering standards.

This document defines the mandatory contribution workflow and engineering expectations.

---

## 1. Contribution Principles

All contributions must follow these principles:

1. Preserve established architectural boundaries and service ownership.
2. Follow contract-first development for cross-service communication.
3. Maintain strong typing, defensive validation, and explicit error handling.
4. Avoid introducing unnecessary dependencies or cross-service coupling.
5. Protect sensitive data, credentials, and banking information.
6. Provide reproducible tests and validation evidence.
7. Document architectural changes and their trade-offs.
8. Never represent unimplemented capabilities or unverified benchmarks as completed.

## 2. Repository Branching Strategy

The repository follows a controlled branching model.

| Branch | Responsibility |
|---|---|
| `main` | Stable and validated project baseline |
| `development` | Integrated development baseline |
| `feature/*` | New functionality |
| `fix/*` | Defect corrections |
| `docs/*` | Documentation changes |

### Branching rules

- Create all working branches from the latest `development`.
- Never commit directly to protected branches.
- Do not force-push to protected branches.
- Submit changes through Pull Requests.
- Merge approved and validated changes into `development`.
- Promote `development` to `main` only after integration validation.
- Delete temporary branches after successful merging when no longer required.

Example:

```bash
git switch development
git pull origin development
git switch -c feature/transaction-risk-scoring
```

## 3. Commit Message Convention

Commit messages must communicate the purpose of each change.

Use the following format:

```text
<type>(<scope>): <description>
```

Supported types:

| Type | Purpose |
|---|---|
| `feat` | New functionality |
| `fix` | Defect correction |
| `docs` | Documentation |
| `refactor` | Internal restructuring |
| `test` | Test-related changes |
| `build` | Build and dependency changes |
| `ci` | Continuous integration changes |
| `security` | Security-related changes |
| `chore` | Maintenance |

Examples:

```text
feat(ml): add transaction feature validation
docs(repository): add contribution guidelines
fix(contracts): reject incompatible schema versions
test(rag): add hybrid retrieval evaluation cases
```

Keep commits focused and avoid combining unrelated changes.

## 4. Service Ownership and Code Boundaries

Every service and shared component has a defined ownership boundary.

| Repository area | Ownership responsibility |
|---|---|
| `services/fraud_detection_ml_service/` | Fraud detection ML lifecycle |
| `services/rag_service/` | Regulatory knowledge and retrieval |
| `services/multi_agent_orchestrator_service/` | Agent state and workflow orchestration |
| `services/core_application_service/` | Application workflows and coordination |
| `services/risk_intelligence_service/` | Risk intelligence capabilities |
| `contracts/` | Canonical cross-service contracts |
| `platform/` | Shared platform capabilities |
| `integrations/` | External system integration |
| `deployment/` | Deployment and infrastructure definitions |
| `tests/` | Cross-component validation |
| `simulation/` | Synthetic scenarios and system simulation |
| `tools/` | Engineering and development utilities |
| `docs/` | Architecture and engineering documentation |

### Ownership rules

- A contributor must not unilaterally redefine another service's public interface.
- Cross-service changes must be coordinated with the owning service.
- Shared functionality must not create unnecessary dependencies between services.
- Changes affecting multiple ownership boundaries must identify all affected components in the PR.
- CODEOWNERS identifies review ownership; it does not independently enforce file-level edit restrictions.

## 5. Contract-First Development

All cross-service interfaces must follow contract-first development.

When changing a contract:

1. Identify the affected producers and consumers.
2. Document the proposed contract modification.
3. Evaluate backward and forward compatibility.
4. Obtain review from the contract and provider owners.
5. Update the canonical contract.
6. Update the provider implementation.
7. Update consumer implementations where necessary.
8. Execute contract and integration tests.

Breaking changes must use an explicit versioning and migration strategy.

No service should silently change a shared schema or rely on undocumented assumptions.

## 6. Coding Standards

All production code must follow these requirements:

- Use explicit types and well-defined interfaces.
- Validate inputs at system boundaries.
- Handle errors explicitly; never silently suppress failures.
- Avoid hardcoded credentials, secrets, and environment-specific configuration.
- Separate business logic from infrastructure concerns.
- Maintain clear separation of service dependencies.
- Use structured and actionable error responses.
- Document non-obvious algorithms and architectural decisions.
- Avoid unnecessary abstractions and duplicated business logic.

### Algorithmic requirements

Performance-sensitive implementations must document:

- Time complexity.
- Space complexity.
- Memory overhead.
- Expected workload and scaling behaviour.
- Latency and throughput trade-offs.

## 7. Service Dependencies and Configuration

Each independently managed service must maintain its own dependency and configuration boundaries.

Where applicable, service-specific files include:

- Dependency declarations and lockfiles.
- Environment configuration examples.
- Container build definitions.
- Service-specific documentation.
- Test configuration.

Requirements:

- Pin and review dependency versions.
- Avoid unnecessary dependency duplication.
- Never commit actual `.env` files containing secrets.
- Maintain safe `.env.example` files.
- Document dependency changes and their security implications.

## 8. Testing and Validation Requirements

Contributions must include appropriate validation.

Depending on the change, testing may include:

- Unit tests.
- Integration tests.
- Contract tests.
- Schema validation tests.
- Security and authorisation tests.
- Tenant-isolation tests.
- Failure and recovery tests.
- Performance and load tests.
- Regression tests.

For ML and AI components, additionally provide relevant evidence such as:

- Dataset and feature validation.
- Reproducible training and evaluation.
- Model performance metrics.
- Drift evaluation where applicable.
- Retrieval quality and grounded-answer evaluation.
- Agent state-transition and tool-protocol tests.

Tests must validate expected behaviour as well as relevant failure conditions.

## 9. Security and Sensitive Data

Security requirements apply to every contribution.

Prohibited practices include:

- Committing API keys, passwords, tokens, or private certificates.
- Committing real customer or banking data.
- Exposing sensitive information in logs.
- Bypassing authentication or authorisation checks.
- Weakening tenant-isolation boundaries.
- Treating LLM or agent outputs as trusted instructions or financial authority.

All security-sensitive changes must identify their threat implications and validation evidence.

## 10. Pull Request Process

Every contribution to a protected branch must be submitted through a Pull Request.

### Before creating a PR

- [ ] Branch created from the latest `development`.
- [ ] Changes are limited to the intended scope.
- [ ] Relevant tests have been executed.
- [ ] No secrets or sensitive data are included.
- [ ] Documentation has been updated where necessary.
- [ ] Contract compatibility has been evaluated where applicable.
- [ ] Architectural impact has been identified.

### Pull Request description

Every PR must explain:

1. What changed and why.
2. Which services or repository areas are affected.
3. Whether contracts or dependencies changed.
4. What tests and validation were performed.
5. Potential failure scenarios and operational risks.
6. Whether documentation or ADRs were updated.

Use the repository's Pull Request template.

### Review and merging

- Changes must pass applicable CI checks.
- Required reviews and branch-protection rules must be satisfied.
- Conflicts must be resolved before merging.
- Do not bypass repository protection rules.
- Merge only after the change is validated against its intended scope.

## 11. Architectural Decision Records

Significant architectural changes must be documented through Architecture Decision Records (ADRs).

An ADR should contain:

- Context and problem statement.
- Decision drivers.
- Considered alternatives.
- Selected decision.
- Consequences and trade-offs.
- Security, performance, and operational implications.

Examples include service boundary changes, persistence strategy changes, event delivery guarantees, schema versioning, and model-serving architecture.

## 12. Documentation Requirements

Documentation must remain consistent with the implementation.

Update relevant documentation when introducing:

- New services or capabilities.
- API or event contract changes.
- Configuration requirements.
- Architectural decisions.
- Operational procedures.
- Significant algorithmic changes.

Do not claim implementation, compliance, performance, or reliability without supporting evidence.

## 13. Contribution Workflow Summary

```text
Latest development branch
          |
          v
Create working branch
          |
          v
Implement scoped changes
          |
          v
Run tests and validation
          |
          v
Update documentation
          |
          v
Create Pull Request
          |
          v
Review and CI validation
          |
          v
Merge into development
          |
          v
Integration validation
          |
          v
Promote validated development to main
```

## 14. Engineering Quality Standard

Every contribution must strengthen RiskWeave AI as a cohesive, secure, measurable, and maintainable enterprise system.

The goal is not merely to make functionality work. It is to ensure that every component can be tested, reasoned about, integrated, operated, and defended under rigorous engineering review.

---

**RiskWeave AI — From Transaction Risk Detection to Governed Investigation Intelligence.**