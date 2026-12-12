from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.conftest import get_qualified_names, run_updater
from codebase_rag.types_defs import NodeType


@pytest.fixture
def java_modules_project(temp_repo: Path) -> Path:
    """Create a Java project for testing module system."""
    project_path = temp_repo / "java_modules_test"
    project_path.mkdir()

    (project_path / "src").mkdir()

    (project_path / "src" / "core.module").mkdir()
    (project_path / "src" / "core.module" / "com").mkdir()
    (project_path / "src" / "core.module" / "com" / "example").mkdir()
    (project_path / "src" / "core.module" / "com" / "example" / "core").mkdir()

    (project_path / "src" / "api.module").mkdir()
    (project_path / "src" / "api.module" / "com").mkdir()
    (project_path / "src" / "api.module" / "com" / "example").mkdir()
    (project_path / "src" / "api.module" / "com" / "example" / "api").mkdir()

    (project_path / "src" / "service.module").mkdir()
    (project_path / "src" / "service.module" / "com").mkdir()
    (project_path / "src" / "service.module" / "com" / "example").mkdir()
    (project_path / "src" / "service.module" / "com" / "example" / "service").mkdir()

    return project_path


def test_module_info_declarations(
    java_modules_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test module-info.java declarations."""
    core_module_info = java_modules_project / "src" / "core.module" / "module-info.java"
    core_module_info.write_text(
        encoding="utf-8",
        data="""
/**
 * Core module providing fundamental utilities and data structures.
 * This module exports core functionality to other modules.
 */
module com.example.core {
    // Export packages to all modules
    exports com.example.core.utils;
    exports com.example.core.data;

    // Qualified exports - only to specific modules
    exports com.example.core.internal to com.example.service, com.example.api;

    // Requires other modules
    requires java.base; // implicit, but can be explicit
    requires java.logging;
    requires transitive java.desktop; // transitive dependency

    // Optional dependencies
    requires static java.compiler; // optional at runtime
    requires static jdk.compiler; // compile-time only

    // Service provider interface
    provides com.example.core.spi.DataProcessor
        with com.example.core.impl.DefaultDataProcessor,
             com.example.core.impl.FastDataProcessor;

    // Service consumer
    uses com.example.core.spi.ConfigurationProvider;
    uses com.example.core.spi.LoggingProvider;

    // Open packages for reflection
    opens com.example.core.model to java.base, java.logging;
    opens com.example.core.config; // to all modules
}
""",
    )

    api_module_info = java_modules_project / "src" / "api.module" / "module-info.java"
    api_module_info.write_text(
        encoding="utf-8",
        data="""
/**
 * API module defining interfaces and contracts.
 */
module com.example.api {
    // Export API packages
    exports com.example.api.interfaces;
    exports com.example.api.dto;
    exports com.example.api.exceptions;

    // Require core module transitively
    requires transitive com.example.core;
    requires java.base;

    // HTTP client for API operations
    requires java.net.http;

    // JSON processing
    requires static com.fasterxml.jackson.core;
    requires static com.fasterxml.jackson.databind;

    // Service definitions
    provides com.example.api.spi.ApiProvider
        with com.example.api.impl.RestApiProvider,
             com.example.api.impl.GraphQLApiProvider;

    uses com.example.api.spi.AuthenticationProvider;
    uses com.example.core.spi.DataProcessor;

    // Open for serialization frameworks
    opens com.example.api.dto to com.fasterxml.jackson.databind;
    opens com.example.api.model;
}
""",
    )

    service_module_info = (
        java_modules_project / "src" / "service.module" / "module-info.java"
    )
    service_module_info.write_text(
        encoding="utf-8",
        data="""
/**
 * Service implementation module.
 */
module com.example.service {
    // Require dependencies
    requires com.example.core;
    requires com.example.api;
    requires java.base;
    requires java.sql;
    requires java.naming;

    // Database connectivity
    requires transitive java.sql.rowset;
    requires static mysql.connector.java;
    requires static postgresql.jdbc;

    // Dependency injection framework
    requires static spring.core;
    requires static spring.context;
    requires static spring.beans;

    // Export service packages
    exports com.example.service.business;
    exports com.example.service.repository to com.example.web, com.example.batch;

    // Service implementations
    provides com.example.api.spi.UserService
        with com.example.service.impl.DatabaseUserService;

    provides com.example.core.spi.ConfigurationProvider
        with com.example.service.config.PropertyFileConfigProvider,
             com.example.service.config.DatabaseConfigProvider;

    // Consume services
    uses com.example.api.spi.AuthenticationProvider;
    uses javax.sql.DataSource;

    // Open for frameworks
    opens com.example.service.entity to
        hibernate.core,
        spring.core,
        com.fasterxml.jackson.databind;

    opens com.example.service.config;
}
""",
    )

    run_updater(java_modules_project, mock_ingestor, skip_if_missing="java")

    assert mock_ingestor.ensure_node_batch.called


def test_modular_application_structure(
    java_modules_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test modular application structure and cross-module dependencies."""
    api_file = (
        java_modules_project
        / "src"
        / "api.module"
        / "com"
        / "example"
        / "api"
        / "UserAPI.java"
    )
    api_file.write_text(
        encoding="utf-8",
        data="""
package com.example.api.interfaces;

import com.example.core.spi.DataProcessor;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.CompletableFuture;

// User management API
public interface UserService {
    CompletableFuture<User> createUser(CreateUserRequest request);
    CompletableFuture<Optional<User>> findUserById(String userId);
    CompletableFuture<List<User>> findUsersByEmail(String email);
    CompletableFuture<Void> updateUser(String userId, UpdateUserRequest request);
    CompletableFuture<Void> deleteUser(String userId);
    CompletableFuture<List<User>> searchUsers(SearchCriteria criteria);
}

// Authentication API
public interface AuthenticationService {
    CompletableFuture<AuthenticationResult> authenticate(Credentials credentials);
    CompletableFuture<Void> logout(String sessionId);
    CompletableFuture<Boolean> validateSession(String sessionId);
    CompletableFuture<RefreshResult> refreshToken(String refreshToken);
}

// Data Transfer Objects
package com.example.api.dto;

import java.time.LocalDateTime;
import java.util.Set;

public record User(
    String id,
    String email,
    String firstName,
    String lastName,
    Set<String> roles,
    LocalDateTime createdAt,
    LocalDateTime lastLoginAt,
    boolean active
) {
    // Validation in compact constructor
    public User {
        if (email == null || !email.contains("@")) {
            throw new IllegalArgumentException("Invalid email");
        }
        if (firstName == null || firstName.trim().isEmpty()) {
            throw new IllegalArgumentException("First name is required");
        }
    }

    public String getFullName() {
        return firstName + " " + lastName;
    }

    public boolean hasRole(String role) {
        return roles.contains(role);
    }
}

public record CreateUserRequest(
    String email,
    String firstName,
    String lastName,
    String password,
    Set<String> roles
) {
    public CreateUserRequest {
        if (email == null || !email.matches("\\\\S+@\\\\S+\\\\.\\\\S+")) {
            throw new IllegalArgumentException("Invalid email format");
        }
        if (password == null || password.length() < 8) {
            throw new IllegalArgumentException("Password must be at least 8 characters");
        }
        if (roles == null) {
            roles = Set.of("USER");
        }
    }
}

public record UpdateUserRequest(
    Optional<String> firstName,
    Optional<String> lastName,
    Optional<Set<String>> roles,
    Optional<Boolean> active
) {}

public record SearchCriteria(
    Optional<String> emailPattern,
    Optional<String> namePattern,
    Optional<Set<String>> roles,
    Optional<Boolean> active,
    int offset,
    int limit
) {
    public SearchCriteria {
        if (offset < 0) {
            throw new IllegalArgumentException("Offset cannot be negative");
        }
        if (limit <= 0 || limit > 1000) {
            throw new IllegalArgumentException("Limit must be between 1 and 1000");
        }
    }
}

public record Credentials(String email, String password) {
    public Credentials {
        if (email == null || password == null) {
            throw new IllegalArgumentException("Email and password are required");
        }
    }
}

public record AuthenticationResult(
    boolean success,
    Optional<String> sessionId,
    Optional<String> accessToken,
    Optional<String> refreshToken,
    Optional<User> user,
    Optional<String> errorMessage
) {}

public record RefreshResult(
    boolean success,
    Optional<String> newAccessToken,
    Optional<String> errorMessage
) {}

// Exception classes
package com.example.api.exceptions;

public class UserNotFoundException extends Exception {
    public UserNotFoundException(String userId) {
        super("User not found: " + userId);
    }
}

public class UserAlreadyExistsException extends Exception {
    public UserAlreadyExistsException(String email) {
        super("User already exists with email: " + email);
    }
}

public class AuthenticationException extends Exception {
    public AuthenticationException(String message) {
        super(message);
    }

    public AuthenticationException(String message, Throwable cause) {
        super(message, cause);
    }
}

public class AuthorizationException extends Exception {
    public AuthorizationException(String message) {
        super(message);
    }
}
""",
    )

    service_file = (
        java_modules_project
        / "src"
        / "service.module"
        / "com"
        / "example"
        / "service"
        / "UserServiceImpl.java"
    )
    service_file.write_text(
        encoding="utf-8",
        data="""
package com.example.service.impl;

import com.example.api.interfaces.*;
import com.example.api.dto.*;
import com.example.api.exceptions.*;
import com.example.core.spi.DataProcessor;
import com.example.core.spi.ConfigurationProvider;

import java.util.*;
import java.util.concurrent.*;
import java.time.LocalDateTime;

// User service implementation
public class DatabaseUserService implements UserService {

    private final UserRepository userRepository;
    private final PasswordEncoder passwordEncoder;
    private final ExecutorService executorService;
    private final DataProcessor dataProcessor;

    public DatabaseUserService(
            UserRepository userRepository,
            PasswordEncoder passwordEncoder,
            DataProcessor dataProcessor) {
        this.userRepository = userRepository;
        this.passwordEncoder = passwordEncoder;
        this.dataProcessor = dataProcessor;
        this.executorService = Executors.newFixedThreadPool(10);
    }

    @Override
    public CompletableFuture<User> createUser(CreateUserRequest request) {
        return CompletableFuture.supplyAsync(() -> {
            try {
                // Check if user exists
                if (userRepository.findByEmail(request.email()).isPresent()) {
                    throw new CompletionException(
                        new UserAlreadyExistsException(request.email())
                    );
                }

                // Process data
                String processedEmail = dataProcessor.process(request.email());
                String hashedPassword = passwordEncoder.encode(request.password());

                // Create user entity
                UserEntity entity = new UserEntity(
                    UUID.randomUUID().toString(),
                    processedEmail,
                    request.firstName(),
                    request.lastName(),
                    hashedPassword,
                    request.roles(),
                    LocalDateTime.now(),
                    null,
                    true
                );

                // Save to database
                UserEntity saved = userRepository.save(entity);
                return mapToUser(saved);

            } catch (Exception e) {
                throw new CompletionException(e);
            }
        }, executorService);
    }

    @Override
    public CompletableFuture<Optional<User>> findUserById(String userId) {
        return CompletableFuture.supplyAsync(() -> {
            return userRepository.findById(userId).map(this::mapToUser);
        }, executorService);
    }

    @Override
    public CompletableFuture<List<User>> findUsersByEmail(String email) {
        return CompletableFuture.supplyAsync(() -> {
            String processedEmail = dataProcessor.process(email);
            return userRepository.findByEmailPattern(processedEmail)
                .stream()
                .map(this::mapToUser)
                .toList();
        }, executorService);
    }

    @Override
    public CompletableFuture<Void> updateUser(String userId, UpdateUserRequest request) {
        return CompletableFuture.runAsync(() -> {
            try {
                UserEntity entity = userRepository.findById(userId)
                    .orElseThrow(() -> new UserNotFoundException(userId));

                // Update fields if present
                request.firstName().ifPresent(entity::setFirstName);
                request.lastName().ifPresent(entity::setLastName);
                request.roles().ifPresent(entity::setRoles);
                request.active().ifPresent(entity::setActive);

                userRepository.save(entity);

            } catch (Exception e) {
                throw new CompletionException(e);
            }
        }, executorService);
    }

    @Override
    public CompletableFuture<Void> deleteUser(String userId) {
        return CompletableFuture.runAsync(() -> {
            if (!userRepository.existsById(userId)) {
                throw new CompletionException(new UserNotFoundException(userId));
            }
            userRepository.deleteById(userId);
        }, executorService);
    }

    @Override
    public CompletableFuture<List<User>> searchUsers(SearchCriteria criteria) {
        return CompletableFuture.supplyAsync(() -> {
            return userRepository.search(criteria)
                .stream()
                .map(this::mapToUser)
                .toList();
        }, executorService);
    }

    private User mapToUser(UserEntity entity) {
        return new User(
            entity.getId(),
            entity.getEmail(),
            entity.getFirstName(),
            entity.getLastName(),
            entity.getRoles(),
            entity.getCreatedAt(),
            entity.getLastLoginAt(),
            entity.isActive()
        );
    }
}

// Authentication service implementation
public class JwtAuthenticationService implements AuthenticationService {

    private final UserRepository userRepository;
    private final PasswordEncoder passwordEncoder;
    private final TokenGenerator tokenGenerator;
    private final SessionManager sessionManager;
    private final ExecutorService executorService;

    public JwtAuthenticationService(
            UserRepository userRepository,
            PasswordEncoder passwordEncoder,
            TokenGenerator tokenGenerator,
            SessionManager sessionManager) {
        this.userRepository = userRepository;
        this.passwordEncoder = passwordEncoder;
        this.tokenGenerator = tokenGenerator;
        this.sessionManager = sessionManager;
        this.executorService = Executors.newCachedThreadPool();
    }

    @Override
    public CompletableFuture<AuthenticationResult> authenticate(Credentials credentials) {
        return CompletableFuture.supplyAsync(() -> {
            try {
                Optional<UserEntity> userOpt = userRepository.findByEmail(credentials.email());

                if (userOpt.isEmpty()) {
                    return new AuthenticationResult(
                        false, Optional.empty(), Optional.empty(),
                        Optional.empty(), Optional.empty(),
                        Optional.of("Invalid credentials")
                    );
                }

                UserEntity user = userOpt.get();

                if (!passwordEncoder.matches(credentials.password(), user.getPasswordHash())) {
                    return new AuthenticationResult(
                        false, Optional.empty(), Optional.empty(),
                        Optional.empty(), Optional.empty(),
                        Optional.of("Invalid credentials")
                    );
                }

                // Generate tokens
                String sessionId = UUID.randomUUID().toString();
                String accessToken = tokenGenerator.generateAccessToken(user);
                String refreshToken = tokenGenerator.generateRefreshToken(user);

                // Create session
                sessionManager.createSession(sessionId, user.getId(), accessToken);

                // Update last login
                user.setLastLoginAt(LocalDateTime.now());
                userRepository.save(user);

                return new AuthenticationResult(
                    true,
                    Optional.of(sessionId),
                    Optional.of(accessToken),
                    Optional.of(refreshToken),
                    Optional.of(mapToUser(user)),
                    Optional.empty()
                );

            } catch (Exception e) {
                return new AuthenticationResult(
                    false, Optional.empty(), Optional.empty(),
                    Optional.empty(), Optional.empty(),
                    Optional.of("Authentication failed: " + e.getMessage())
                );
            }
        }, executorService);
    }

    @Override
    public CompletableFuture<Void> logout(String sessionId) {
        return CompletableFuture.runAsync(() -> {
            sessionManager.invalidateSession(sessionId);
        }, executorService);
    }

    @Override
    public CompletableFuture<Boolean> validateSession(String sessionId) {
        return CompletableFuture.supplyAsync(() -> {
            return sessionManager.isSessionValid(sessionId);
        }, executorService);
    }

    @Override
    public CompletableFuture<RefreshResult> refreshToken(String refreshToken) {
        return CompletableFuture.supplyAsync(() -> {
            try {
                String userId = tokenGenerator.extractUserIdFromRefreshToken(refreshToken);
                UserEntity user = userRepository.findById(userId)
                    .orElseThrow(() -> new AuthenticationException("User not found"));

                String newAccessToken = tokenGenerator.generateAccessToken(user);

                return new RefreshResult(
                    true,
                    Optional.of(newAccessToken),
                    Optional.empty()
                );

            } catch (Exception e) {
                return new RefreshResult(
                    false,
                    Optional.empty(),
                    Optional.of("Token refresh failed: " + e.getMessage())
                );
            }
        }, executorService);
    }

    private User mapToUser(UserEntity entity) {
        return new User(
            entity.getId(),
            entity.getEmail(),
            entity.getFirstName(),
            entity.getLastName(),
            entity.getRoles(),
            entity.getCreatedAt(),
            entity.getLastLoginAt(),
            entity.isActive()
        );
    }
}

// Supporting classes
interface UserRepository {
    Optional<UserEntity> findById(String id);
    Optional<UserEntity> findByEmail(String email);
    List<UserEntity> findByEmailPattern(String pattern);
    List<UserEntity> search(SearchCriteria criteria);
    UserEntity save(UserEntity entity);
    void deleteById(String id);
    boolean existsById(String id);
}

interface PasswordEncoder {
    String encode(String password);
    boolean matches(String password, String hash);
}

interface TokenGenerator {
    String generateAccessToken(UserEntity user);
    String generateRefreshToken(UserEntity user);
    String extractUserIdFromRefreshToken(String token);
}

interface SessionManager {
    void createSession(String sessionId, String userId, String accessToken);
    void invalidateSession(String sessionId);
    boolean isSessionValid(String sessionId);
}

class UserEntity {
    private String id;
    private String email;
    private String firstName;
    private String lastName;
    private String passwordHash;
    private Set<String> roles;
    private LocalDateTime createdAt;
    private LocalDateTime lastLoginAt;
    private boolean active;

    // Constructor, getters, setters...
    public UserEntity(String id, String email, String firstName, String lastName,
                     String passwordHash, Set<String> roles, LocalDateTime createdAt,
                     LocalDateTime lastLoginAt, boolean active) {
        this.id = id;
        this.email = email;
        this.firstName = firstName;
        this.lastName = lastName;
        this.passwordHash = passwordHash;
        this.roles = roles;
        this.createdAt = createdAt;
        this.lastLoginAt = lastLoginAt;
        this.active = active;
    }

    // Getters and setters
    public String getId() { return id; }
    public String getEmail() { return email; }
    public String getFirstName() { return firstName; }
    public void setFirstName(String firstName) { this.firstName = firstName; }
    public String getLastName() { return lastName; }
    public void setLastName(String lastName) { this.lastName = lastName; }
    public String getPasswordHash() { return passwordHash; }
    public Set<String> getRoles() { return roles; }
    public void setRoles(Set<String> roles) { this.roles = roles; }
    public LocalDateTime getCreatedAt() { return createdAt; }
    public LocalDateTime getLastLoginAt() { return lastLoginAt; }
    public void setLastLoginAt(LocalDateTime lastLoginAt) { this.lastLoginAt = lastLoginAt; }
    public boolean isActive() { return active; }
    public void setActive(boolean active) { this.active = active; }
}
""",
    )

    run_updater(java_modules_project, mock_ingestor, skip_if_missing="java")

    all_calls = mock_ingestor.ensure_node_batch.call_args_list

    class_calls = [call for call in all_calls if call[0][0] == NodeType.CLASS]
    interface_calls = [call for call in all_calls if call[0][0] == NodeType.INTERFACE]

    created_classes = get_qualified_names(class_calls)
    get_qualified_names(interface_calls)

    api_classes = [cls for cls in created_classes if "api.module" in cls]
    service_classes = [cls for cls in created_classes if "service.module" in cls]

    assert len(api_classes) > 0, "No API module classes detected"
    assert len(service_classes) > 0, "No Service module classes detected"
