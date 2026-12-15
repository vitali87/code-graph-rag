from pathlib import Path
from unittest.mock import MagicMock

import pytest

from codebase_rag.tests.conftest import get_node_names, get_qualified_names, run_updater
from codebase_rag.types_defs import NodeType


@pytest.fixture
def java_real_world_project(temp_repo: Path) -> Path:
    """Create a Java project with real-world enterprise patterns."""
    project_path = temp_repo / "java_real_world_test"
    project_path.mkdir()

    (project_path / "src").mkdir()
    (project_path / "src" / "main").mkdir()
    (project_path / "src" / "main" / "java").mkdir()
    (project_path / "src" / "main" / "java" / "com").mkdir()
    (project_path / "src" / "main" / "java" / "com" / "example").mkdir()

    return project_path


def test_spring_framework_annotations(
    java_real_world_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test Spring Framework annotation patterns."""
    test_file = (
        java_real_world_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "SpringExample.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

import org.springframework.stereotype.*;
import org.springframework.beans.factory.annotation.*;
import org.springframework.web.bind.annotation.*;
import org.springframework.context.annotation.*;

@Component
public class MessageService {
    @Value("${app.message:Hello World}")
    private String message;

    public String getMessage() {
        return message;
    }
}

@Service
public class UserService {
    @Autowired
    private UserRepository userRepository;

    @Autowired
    private MessageService messageService;

    public User findById(Long id) {
        return userRepository.findById(id);
    }

    public String getWelcomeMessage() {
        return messageService.getMessage();
    }
}

@Repository
public class UserRepository {
    @Autowired
    private DatabaseConnection connection;

    public User findById(Long id) {
        // Database query logic
        return new User(id, "User" + id);
    }

    public void save(User user) {
        // Save logic
    }
}

@RestController
@RequestMapping("/api/users")
public class UserController {
    @Autowired
    private UserService userService;

    @GetMapping("/{id}")
    public User getUser(@PathVariable Long id) {
        return userService.findById(id);
    }

    @PostMapping
    public User createUser(@RequestBody User user) {
        // Create user logic
        return user;
    }

    @GetMapping("/welcome")
    public String welcome() {
        return userService.getWelcomeMessage();
    }
}

@Controller
public class WebController {
    @Autowired
    private UserService userService;

    @RequestMapping("/users/{id}")
    public String showUser(@PathVariable Long id, Model model) {
        User user = userService.findById(id);
        model.addAttribute("user", user);
        return "user-detail";
    }
}

public class User {
    private Long id;
    private String name;

    public User(Long id, String name) {
        this.id = id;
        this.name = name;
    }

    public Long getId() { return id; }
    public String getName() { return name; }
    public void setName(String name) { this.name = name; }
}

@Component
public class DatabaseConnection {
    @Value("${db.url}")
    private String url;

    @PostConstruct
    public void init() {
        // Initialize connection
    }
}
""",
    )

    run_updater(java_real_world_project, mock_ingestor, skip_if_missing="java")

    created_classes = get_node_names(mock_ingestor, "Class")
    project_name = java_real_world_project.name

    expected_classes = {
        f"{project_name}.src.main.java.com.example.SpringExample.MessageService",
        f"{project_name}.src.main.java.com.example.SpringExample.UserService",
        f"{project_name}.src.main.java.com.example.SpringExample.UserRepository",
        f"{project_name}.src.main.java.com.example.SpringExample.UserController",
        f"{project_name}.src.main.java.com.example.SpringExample.WebController",
        f"{project_name}.src.main.java.com.example.SpringExample.User",
        f"{project_name}.src.main.java.com.example.SpringExample.DatabaseConnection",
    }

    missing_classes = expected_classes - created_classes
    assert not missing_classes, (
        f"Missing Spring components: {sorted(list(missing_classes))}"
    )


def test_design_patterns_singleton_factory(
    java_real_world_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test Singleton and Factory design patterns."""
    test_file = (
        java_real_world_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "DesignPatterns.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

// Singleton Pattern
public class DatabaseManager {
    private static volatile DatabaseManager instance;
    private String connectionString;

    private DatabaseManager() {
        this.connectionString = "jdbc:mysql://localhost:3306/app";
    }

    public static DatabaseManager getInstance() {
        if (instance == null) {
            synchronized (DatabaseManager.class) {
                if (instance == null) {
                    instance = new DatabaseManager();
                }
            }
        }
        return instance;
    }

    public String getConnectionString() {
        return connectionString;
    }
}

// Factory Pattern
interface Vehicle {
    void start();
    void stop();
    String getType();
}

class Car implements Vehicle {
    private String model;

    public Car(String model) {
        this.model = model;
    }

    @Override
    public void start() {
        System.out.println("Car " + model + " starting engine");
    }

    @Override
    public void stop() {
        System.out.println("Car " + model + " stopping engine");
    }

    @Override
    public String getType() {
        return "Car: " + model;
    }
}

class Motorcycle implements Vehicle {
    private String brand;

    public Motorcycle(String brand) {
        this.brand = brand;
    }

    @Override
    public void start() {
        System.out.println("Motorcycle " + brand + " starting engine");
    }

    @Override
    public void stop() {
        System.out.println("Motorcycle " + brand + " stopping engine");
    }

    @Override
    public String getType() {
        return "Motorcycle: " + brand;
    }
}

public class VehicleFactory {
    public static Vehicle createVehicle(String type, String model) {
        switch (type.toLowerCase()) {
            case "car":
                return new Car(model);
            case "motorcycle":
                return new Motorcycle(model);
            default:
                throw new IllegalArgumentException("Unknown vehicle type: " + type);
        }
    }
}

// Abstract Factory Pattern
abstract class UIFactory {
    public abstract Button createButton();
    public abstract TextField createTextField();
}

interface Button {
    void click();
    void render();
}

interface TextField {
    void setText(String text);
    String getText();
}

class WindowsUIFactory extends UIFactory {
    @Override
    public Button createButton() {
        return new WindowsButton();
    }

    @Override
    public TextField createTextField() {
        return new WindowsTextField();
    }
}

class WindowsButton implements Button {
    @Override
    public void click() {
        System.out.println("Windows button clicked");
    }

    @Override
    public void render() {
        System.out.println("Rendering Windows button");
    }
}

class WindowsTextField implements TextField {
    private String text = "";

    @Override
    public void setText(String text) {
        this.text = text;
    }

    @Override
    public String getText() {
        return text;
    }
}
""",
    )

    run_updater(java_real_world_project, mock_ingestor, skip_if_missing="java")

    all_calls = mock_ingestor.ensure_node_batch.call_args_list
    class_calls = [call for call in all_calls if call[0][0] == NodeType.CLASS]
    interface_calls = [call for call in all_calls if call[0][0] == NodeType.INTERFACE]

    created_classes = get_qualified_names(class_calls)
    created_interfaces = get_qualified_names(interface_calls)

    project_name = java_real_world_project.name
    expected_classes = {
        f"{project_name}.src.main.java.com.example.DesignPatterns.DatabaseManager",
        f"{project_name}.src.main.java.com.example.DesignPatterns.Car",
        f"{project_name}.src.main.java.com.example.DesignPatterns.Motorcycle",
        f"{project_name}.src.main.java.com.example.DesignPatterns.VehicleFactory",
        f"{project_name}.src.main.java.com.example.DesignPatterns.UIFactory",
        f"{project_name}.src.main.java.com.example.DesignPatterns.WindowsUIFactory",
        f"{project_name}.src.main.java.com.example.DesignPatterns.WindowsButton",
        f"{project_name}.src.main.java.com.example.DesignPatterns.WindowsTextField",
    }

    expected_interfaces = {
        f"{project_name}.src.main.java.com.example.DesignPatterns.Vehicle",
        f"{project_name}.src.main.java.com.example.DesignPatterns.Button",
        f"{project_name}.src.main.java.com.example.DesignPatterns.TextField",
    }

    missing_classes = expected_classes - created_classes
    missing_interfaces = expected_interfaces - created_interfaces

    assert not missing_classes, (
        f"Missing design pattern classes: {sorted(list(missing_classes))}"
    )
    assert not missing_interfaces, (
        f"Missing design pattern interfaces: {sorted(list(missing_interfaces))}"
    )


def test_dao_repository_patterns(
    java_real_world_project: Path,
    mock_ingestor: MagicMock,
) -> None:
    """Test DAO and Repository pattern implementations."""
    test_file = (
        java_real_world_project
        / "src"
        / "main"
        / "java"
        / "com"
        / "example"
        / "DataAccess.java"
    )
    test_file.write_text(
        encoding="utf-8",
        data="""
package com.example;

import java.util.*;

// Entity class
class Customer {
    private Long id;
    private String name;
    private String email;
    private Date createdAt;

    public Customer() {}

    public Customer(Long id, String name, String email) {
        this.id = id;
        this.name = name;
        this.email = email;
        this.createdAt = new Date();
    }

    // Getters and setters
    public Long getId() { return id; }
    public void setId(Long id) { this.id = id; }
    public String getName() { return name; }
    public void setName(String name) { this.name = name; }
    public String getEmail() { return email; }
    public void setEmail(String email) { this.email = email; }
    public Date getCreatedAt() { return createdAt; }
    public void setCreatedAt(Date createdAt) { this.createdAt = createdAt; }
}

// Generic DAO interface
interface BaseDao<T, ID> {
    T save(T entity);
    T findById(ID id);
    List<T> findAll();
    void update(T entity);
    void delete(ID id);
    boolean exists(ID id);
}

// Customer DAO interface
interface CustomerDao extends BaseDao<Customer, Long> {
    List<Customer> findByName(String name);
    Customer findByEmail(String email);
    List<Customer> findByEmailDomain(String domain);
    List<Customer> findCreatedAfter(Date date);
}

// JPA-style Customer DAO implementation
class JpaCustomerDao implements CustomerDao {
    private Map<Long, Customer> database = new HashMap<>();
    private Long nextId = 1L;

    @Override
    public Customer save(Customer customer) {
        if (customer.getId() == null) {
            customer.setId(nextId++);
        }
        database.put(customer.getId(), customer);
        return customer;
    }

    @Override
    public Customer findById(Long id) {
        return database.get(id);
    }

    @Override
    public List<Customer> findAll() {
        return new ArrayList<>(database.values());
    }

    @Override
    public void update(Customer customer) {
        if (customer.getId() != null && database.containsKey(customer.getId())) {
            database.put(customer.getId(), customer);
        }
    }

    @Override
    public void delete(Long id) {
        database.remove(id);
    }

    @Override
    public boolean exists(Long id) {
        return database.containsKey(id);
    }

    @Override
    public List<Customer> findByName(String name) {
        return database.values().stream()
            .filter(c -> name.equals(c.getName()))
            .collect(Collectors.toList());
    }

    @Override
    public Customer findByEmail(String email) {
        return database.values().stream()
            .filter(c -> email.equals(c.getEmail()))
            .findFirst()
            .orElse(null);
    }

    @Override
    public List<Customer> findByEmailDomain(String domain) {
        return database.values().stream()
            .filter(c -> c.getEmail() != null && c.getEmail().endsWith("@" + domain))
            .collect(Collectors.toList());
    }

    @Override
    public List<Customer> findCreatedAfter(Date date) {
        return database.values().stream()
            .filter(c -> c.getCreatedAt().after(date))
            .collect(Collectors.toList());
    }
}

// Repository pattern with business logic
class CustomerRepository {
    private CustomerDao customerDao;

    public CustomerRepository(CustomerDao customerDao) {
        this.customerDao = customerDao;
    }

    public Customer createCustomer(String name, String email) {
        // Business validation
        if (name == null || name.trim().isEmpty()) {
            throw new IllegalArgumentException("Customer name cannot be empty");
        }

        if (email == null || !email.contains("@")) {
            throw new IllegalArgumentException("Invalid email address");
        }

        // Check for duplicate email
        Customer existing = customerDao.findByEmail(email);
        if (existing != null) {
            throw new IllegalArgumentException("Customer with email already exists");
        }

        Customer customer = new Customer(null, name.trim(), email.toLowerCase());
        return customerDao.save(customer);
    }

    public Customer getCustomerById(Long id) {
        if (id == null) {
            throw new IllegalArgumentException("Customer ID cannot be null");
        }
        return customerDao.findById(id);
    }

    public List<Customer> searchCustomers(String searchTerm) {
        if (searchTerm == null || searchTerm.trim().isEmpty()) {
            return customerDao.findAll();
        }

        List<Customer> results = new ArrayList<>();

        // Search by name
        results.addAll(customerDao.findByName(searchTerm));

        // Search by email if it looks like an email
        if (searchTerm.contains("@")) {
            Customer emailResult = customerDao.findByEmail(searchTerm);
            if (emailResult != null && !results.contains(emailResult)) {
                results.add(emailResult);
            }
        }

        return results;
    }

    public void updateCustomer(Customer customer) {
        if (customer == null || customer.getId() == null) {
            throw new IllegalArgumentException("Customer and ID cannot be null");
        }

        if (!customerDao.exists(customer.getId())) {
            throw new IllegalArgumentException("Customer not found");
        }

        customerDao.update(customer);
    }

    public void deleteCustomer(Long id) {
        if (id == null) {
            throw new IllegalArgumentException("Customer ID cannot be null");
        }

        if (!customerDao.exists(id)) {
            throw new IllegalArgumentException("Customer not found");
        }

        customerDao.delete(id);
    }
}
""",
    )

    run_updater(java_real_world_project, mock_ingestor, skip_if_missing="java")

    all_calls = mock_ingestor.ensure_node_batch.call_args_list
    class_calls = [call for call in all_calls if call[0][0] == NodeType.CLASS]
    interface_calls = [call for call in all_calls if call[0][0] == NodeType.INTERFACE]

    created_classes = get_qualified_names(class_calls)
    created_interfaces = get_qualified_names(interface_calls)

    project_name = java_real_world_project.name
    expected_classes = {
        f"{project_name}.src.main.java.com.example.DataAccess.Customer",
        f"{project_name}.src.main.java.com.example.DataAccess.JpaCustomerDao",
        f"{project_name}.src.main.java.com.example.DataAccess.CustomerRepository",
    }

    expected_interfaces = {
        f"{project_name}.src.main.java.com.example.DataAccess.BaseDao",
        f"{project_name}.src.main.java.com.example.DataAccess.CustomerDao",
    }

    missing_classes = expected_classes - created_classes
    missing_interfaces = expected_interfaces - created_interfaces

    assert not missing_classes, f"Missing DAO classes: {sorted(list(missing_classes))}"
    assert not missing_interfaces, (
        f"Missing DAO interfaces: {sorted(list(missing_interfaces))}"
    )
