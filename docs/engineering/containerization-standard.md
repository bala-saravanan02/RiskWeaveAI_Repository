# Containerization Standard

**Project:** RiskWeave AI  
**Status:** Approved  
**Scope:** All five independently deployable services  
**Runtime:** Python 3.13  
**Container Engine:** Docker

## 1. Purpose

Establish a consistent containerization standard that supports independent service builds, deployment, security, scalability and reproducibility.

## 2. Independent Service Images

Each service MUST:

- Maintain its own Dockerfile.
- Build independently.
- Produce an independently versioned container image.
- Install dependencies from its own `pyproject.toml` and `uv.lock`.
- Avoid depending on another service's container filesystem or installed packages.

A shared deployment layer coordinates service execution without combining services into a single application container.

## 3. Build Architecture

Multi-stage Docker builds MUST be used.

### Build stage

The build stage is responsible for:

- Establishing the approved Python runtime.
- Installing the approved dependency manager.
- Resolving dependencies using the service's committed lockfile.
- Preparing application artifacts.
- Separating build-time dependencies from runtime dependencies.

### Runtime stage

The runtime stage MUST:

- Contain only application artifacts and required runtime dependencies.
- Exclude unnecessary build tools and development dependencies.
- Run the service using a non-root user.
- Expose only the ports required by the service.
- Start the service using its defined production entrypoint.

## 4. Base Image Governance

- Use trusted and maintained base images.
- Pin base image versions.
- Use image digests for production reproducibility.
- Assess base-image vulnerabilities.
- Document runtime compatibility requirements.
- Rebuild images when security updates are required.

## 5. Dependency Installation

- Use the service-specific `uv.lock`.
- Enforce locked dependency installation.
- Exclude development-only dependency groups from production images.
- Avoid unbounded dependency resolution during image builds.
- Ensure dependency installation is reproducible.

## 6. Security Requirements

Production images MUST:

- Run as non-root.
- Exclude secrets and credentials.
- Avoid unnecessary packages and utilities.
- Use secure file permissions.
- Receive configuration through runtime injection.
- Undergo vulnerability scanning.

Container images MUST NOT contain `.env` files, production credentials, private keys or other sensitive information.

## 7. Configuration Management

- Service configuration MUST be injected at runtime.
- Each service owns its configuration schema.
- `.env.example` files contain safe placeholders and variable documentation only.
- Production secrets MUST be obtained through an approved secrets-management mechanism.
- Configuration validation MUST occur during service startup.

## 8. Health and Lifecycle Management

Each service MUST define appropriate health checks.

Health monitoring SHOULD distinguish:

- Liveness: whether the process is functioning.
- Readiness: whether the service can accept requests.
- Dependency health: whether required external dependencies are available.

Health-check failures MUST NOT expose sensitive internal information.

## 9. Networking

- Services MUST expose only necessary interfaces and ports.
- Internal service communication MUST use explicitly defined endpoints.
- Network access SHOULD follow least-privilege principles.
- Service identity and authorization MUST NOT rely solely on network location.

## 10. Image Reproducibility

Container builds MUST control:

- Python runtime version.
- Base image digest.
- Dependency lockfile.
- Build-time dependencies.
- Operating-system packages.
- Native library requirements.
- Application source revision.

Builds SHOULD produce traceable image metadata, including service identity, version and source revision.

## 11. Image Vulnerability Management

- Scan base images and resulting application images.
- Assess findings according to severity and exploitability.
- Block critical vulnerabilities in CI.
- Track remediation of high-severity findings.
- Document accepted risks.
- Rebuild affected images after security updates.

Automated enforcement will be implemented through the security and CI work packages.

## 12. Deployment Ownership

Each service owns its image build definition and runtime requirements.

The shared deployment layer coordinates:

- Image selection and versioning.
- Runtime configuration.
- Networking.
- Health monitoring.
- Service lifecycle.
- Deployment dependencies.

## 13. Enforcement

This document defines the approved containerization policy.

Automated enforcement will be introduced through Docker build validation, security scanning, CI and deployment checks. A requirement MUST NOT be considered enforced until its corresponding validation mechanism exists.