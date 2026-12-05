# RiskWeave AI
# Development Environment Engineering Standard

**Document ID:** RW-ENG-WP02-001  
**Module:** Module 03 — Engineering Foundation & Platform Infrastructure  
**Work Package:** WP02 — Development Environment  
**Status:** Architecture decisions approved; implementation pending  
**Scope:** All five application services

---

## 1. Purpose

This document establishes the mandatory development environment standards for RiskWeave AI.

Its purpose is to ensure that every service can be independently developed, configured, built, tested, packaged, and executed while maintaining consistency across the repository.

The architecture follows:

**Centralised governance with independently managed service environments.**

Centralised governance establishes common engineering rules. Individual services retain ownership of their runtime, dependencies, configuration, and containerisation.

## 2. Scope

The standard applies to:

1. Core Application Service.
2. Fraud Detection ML Service.
3. RAG Service.
4. Risk Intelligence Service.
5. Multi-Agent Orchestrator Service.

No service is exempt from the development environment requirements.

## 3. DE-01 — Runtime Governance

### 3.1 Centralised runtime policy

The repository must maintain a central runtime governance policy defining:

- Approved runtime families.
- Supported runtime versions.
- End-of-life and deprecation handling.
- Security update requirements.
- Runtime upgrade procedures.
- Compatibility validation requirements.

### 3.2 Independent service runtime ownership

Each service must explicitly declare its runtime version.

Services may use different runtime versions when justified by technical requirements and permitted by the central runtime policy.

### 3.3 Runtime upgrade requirements

Runtime upgrades must undergo:

- Compatibility assessment.
- Dependency compatibility validation.
- Service-level regression testing.
- Relevant integration testing.
- Documentation updates.

No runtime upgrade should be applied blindly across all services.

## 4. DE-02 — Dependency Isolation and Governance

### 4.1 Independent dependency ownership

Each service must maintain its own:

- Dependency manifest.
- Dependency lockfile.
- Production dependency definitions.
- Development and testing dependency definitions.
- Dependency upgrade history.

The exact filenames and tooling will be selected after the implementation technology is formally approved.

### 4.2 Dependency classification

Dependencies must be classified into:

1. Production dependencies.
2. Development dependencies.
3. Testing dependencies.
4. Build-time dependencies.

Development and testing tools must not automatically become production runtime dependencies.

### 4.3 Dependency resolution

- Direct dependencies must be explicitly declared.
- Transitive dependencies must be captured through the lockfile.
- Uncontrolled dependency installation is prohibited in reproducible builds.
- Dependency versions must follow the service's compatibility requirements.

### 4.4 Cross-service isolation

One service must not rely on another service's installed runtime packages.

A dependency upgrade in one service must not automatically modify another service's dependency environment.

### 4.5 Shared functionality

Shared functionality must be introduced through explicitly governed and versioned internal packages or service contracts.

A central shared runtime dependency file must not be introduced as a shortcut for sharing dependencies.

### 4.6 Vulnerability management

Dependency vulnerabilities must be:

- Detected through automated or scheduled assessment.
- Classified by severity and exposure.
- Assigned remediation priorities.
- Patched and validated.
- Documented when remediation requires temporary deferral.

## 5. DE-03 — Configuration Management

### 5.1 Configuration ownership

Every service owns its configuration schema, configuration definitions, defaults, and validation logic.

The repository defines common configuration governance standards.

### 5.2 Environment separation

The configuration architecture must support:

- Local development.
- Testing.
- Staging.
- Production.

Environment-specific configuration must not be embedded directly into application business logic.

### 5.3 Configuration hierarchy

A common precedence model must be used:

1. Application-safe defaults.
2. Environment-specific configuration.
3. Explicit deployment configuration.
4. Runtime-injected configuration overrides.

Higher-precedence configuration must be validated before application execution.

Actual secrets must be retrieved through the approved secrets-management mechanism, not treated as ordinary configuration defaults.

### 5.4 Configuration validation

Each service must define:

- Required configuration fields.
- Optional configuration fields.
- Data types and allowed values.
- Validation constraints.
- Safe defaults.
- Startup failure conditions.

Missing mandatory configuration must produce an explicit startup failure.

Silent fallback to unsafe configuration is prohibited.

### 5.5 Naming conventions

Environment variables must follow a consistent repository-wide naming convention with service-specific namespaces.

Each service must document its required variables in its `.env.example` file.

## 6. DE-04 — Secrets Management

### 6.1 Secret classification

Secrets include:

- Database credentials.
- Banking integration credentials.
- LLM provider API keys.
- Vector database credentials.
- Message broker credentials.
- Signing keys.
- Encryption keys.
- Authentication tokens.

### 6.2 Secret storage

- Actual secrets must never be committed to Git.
- Production secrets must never be stored in `.env` files.
- Secrets must be stored and managed through a dedicated secrets-management mechanism.
- Secret access must be restricted to authorised services and workloads.

### 6.3 Secret access

Every service must follow least-privilege access.

A service must not receive credentials belonging to unrelated services unless explicitly justified and authorised.

### 6.4 Rotation and audit

The secrets-management architecture must support:

- Credential rotation.
- Access auditing.
- Revocation.
- Secure distribution.
- Failure handling.

### 6.5 Environment templates

`.env.example` files may contain:

- Variable names.
- Descriptions.
- Safe non-sensitive defaults.
- Clearly marked placeholders.

They must never contain actual credentials.

## 7. DE-05 — Containerisation Strategy

### 7.1 Independent service images

Every service must maintain its own Dockerfile and independently buildable container image.

Each service image must have independent versioning.

### 7.2 Container build standards

Container builds must:

- Use approved and controlled base images.
- Pin relevant build inputs.
- Install dependencies through the service's locked dependency set.
- Minimise unnecessary image layers and packages.
- Avoid embedding credentials.
- Support reproducible build procedures.

### 7.3 Runtime security

Containers must:

- Execute as non-root users wherever technically feasible.
- Use minimal runtime images.
- Avoid unnecessary privileges.
- Expose only required ports.
- Receive configuration and secrets at runtime.
- Undergo vulnerability scanning.

### 7.4 Deployment orchestration

Service containers must remain independently buildable and deployable.

The deployment layer is responsible for coordinating multi-service execution, networking, configuration injection, and service dependencies.

Combining all five services into one application container is prohibited.

## 8. DE-06 — Environment Reproducibility

### 8.1 Reproducible environment requirements

Each service must provide documented procedures for:

- Environment setup.
- Dependency installation.
- Configuration preparation.
- Container image building.
- Service startup.
- Test execution.
- Environment validation.

### 8.2 Build consistency

Builds must use:

- Declared runtime versions.
- Dependency lockfiles.
- Controlled build inputs.
- Documented build procedures.
- Approved container build definitions.

### 8.3 Startup validation

Services must validate:

- Mandatory configuration.
- Required secrets availability.
- Dependency connectivity where required.
- Runtime compatibility.
- Essential service prerequisites.

A service must not report successful readiness while mandatory initialization has failed.

### 8.4 CI validation

The CI system must eventually verify:

- Dependency consistency.
- Lockfile integrity.
- Configuration schema validity.
- Container build success.
- Container security checks.
- Relevant automated tests.
- Reproducibility requirements.

### 8.5 Reproducibility limitations

Identical application dependencies alone do not guarantee identical execution across environments.

The engineering process must also account for:

- Operating system.
- CPU architecture.
- Native libraries.
- Runtime implementation.
- External build inputs.
- Environment-specific infrastructure.

These differences must be documented and controlled where relevant.

---

## 9. Mandatory Service-Level Structure

All five services must follow the same baseline environment-management structure.

```text
services/
│
├── core_application_service/
│   ├── config/
│   ├── .env.example
│   ├── Dockerfile
│   └── dependency manifests and lockfiles
│
├── fraud_detection_ml_service/
│   ├── config/
│   ├── data/
│   ├── .env.example
│   ├── Dockerfile
│   └── dependency manifests and lockfiles
│
├── rag_service/
│   ├── config/
│   ├── data/
│   ├── .env.example
│   ├── Dockerfile
│   └── dependency manifests and lockfiles
│
├── risk_intelligence_service/
│   ├── config/
│   ├── .env.example
│   ├── Dockerfile
│   └── dependency manifests and lockfiles
│
└── multi_agent_orchestrator_service/
    ├── config/
    ├── .env.example
    ├── Dockerfile
    └── dependency manifests and lockfiles
```

The dependency filenames will be determined by the approved technology and package-management decisions.

The `data/` directories are shown only for services that own relevant datasets or corpus assets. Runtime databases and persistent storage must not be confused with repository-managed data fixtures.

## 10. Centralised Governance Location

The following documentation ownership is proposed:

```text
docs/
└── engineering/
    ├── development-environment-standard.md
    └── runtime-governance-policy.md
```

The first document defines the overall development environment standard.

The second will contain the detailed approved runtime compatibility policy and support lifecycle.

The actual runtime and package-manager selections remain subject to separate technology decisions.

## 11. WP02 Acceptance Criteria

WP02 must not be considered complete until the following conditions are satisfied.

| ID | Acceptance criterion |
|---|---|
| AC-01 | All five services have documented runtime ownership |
| AC-02 | Independent dependency manifests and lockfiles are established |
| AC-03 | Dependency isolation is validated |
| AC-04 | Service-specific configuration schemas are established |
| AC-05 | Configuration validation and precedence are implemented |
| AC-06 | Secrets-management integration is established |
| AC-07 | All five services have independent container build definitions |
| AC-08 | Container security requirements are validated |
| AC-09 | Reproducible setup and build procedures are documented |
| AC-10 | CI validates the applicable environment requirements |

## 12. Architecture Decisions Register

| Decision ID | Decision | Status |
|---|---|---|
| DE-01 | Centralised Runtime Governance | Approved |
| DE-02 | Dependency Isolation and Governance | Approved |
| DE-03 | Configuration Management | Approved |
| DE-04 | Secrets Management | Approved |
| DE-05 | Independent Service Containerisation | Approved |
| DE-06 | Environment Reproducibility | Approved |

## 13. Implementation Boundary

This standard establishes the architectural requirements. It does not imply that the required files, tools, integrations, or automation have already been implemented.

Technology selection, configuration schemas, package-manager selection, secrets provider selection, and deployment tooling must be addressed through the appropriate implementation decisions.

All implementation changes must follow the repository contribution and Pull Request governance.

---

**RiskWeave AI — Engineering Foundation**

**Document status:** Proposed consolidated engineering standard for review and approval.