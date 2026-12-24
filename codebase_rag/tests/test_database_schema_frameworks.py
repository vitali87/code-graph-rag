from __future__ import annotations

from pathlib import Path

import pytest

from codebase_rag.tests.test_database_schema import _build, _db


@pytest.mark.parametrize(
    ("files", "model"),
    [
        (
            {
                "User.java": """import jakarta.persistence.*;
@Entity @Table(name="users")
class User {
    @Column(name="email") String mail;
    void store(User user) { user.mail = "x"; }
    String show(User user) { return user.mail; }
}
"""
            },
            "User",
        ),
        (
            {
                "user.go": """package users
type User struct {
  Mail string `gorm:"column:email"`
}
func store(user *User) { user.Mail = "x" }
func show(user User) string { return user.Mail }
""",
                "tables.go": """package users
func (User) TableName() string { return "users" }
""",
            },
            "User",
        ),
        (
            {
                "User.cs": """public class User {
    [Column("email")]
    public string Mail { get; set; }
    public void Store(User u) { u.Mail = "x"; }
    public string Show(User u) { return u.Mail; }
}
""",
                "App.cs": "class App : DbContext { public DbSet<User> Users { get; set; } }",
            },
            "User",
        ),
        (
            {
                "user.ts": """@Entity("users")
export class User {
    @Column({ name: "email" }) mail: string;
}
function store(u: User) { u.mail = "x"; }
function show(u: User) { return u.mail; }
"""
            },
            "User",
        ),
        (
            {
                "shop/models.py": """from django.db import models
class User(models.Model):
    mail = models.EmailField(db_column="email")
    class Meta:
        db_table = "users"
def store(user: User):
    user.mail = "x"
def show():
    return User.objects.get(id=1).mail
"""
            },
            "User",
        ),
    ],
)
def test_model_overrides_and_typed_access(
    tmp_path: Path, files: dict[str, str], model: str
) -> None:
    for path in files:
        name = {
            ".ts": "typescript",
            ".cs": "c_sharp",
            ".go": "go",
            ".py": "python",
            ".java": "java",
        }[Path(path).suffix]
        pytest.importorskip(f"tree_sitter_{name}")
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=files)
        assert db.fetch_all(
            "MATCH (c)-[:MAPS_TO]->(t:Table) RETURN c.name AS model, t.name AS tbl"
        ) == [{"model": model, "tbl": "users"}]
        for rel, method in (("READS_COLUMN", "show"), ("WRITES_COLUMN", "store")):
            rows = db.fetch_all(
                f"MATCH (f)-[r:{rel}]->(c:Column) WHERE r.via = 'orm' "
                "RETURN f.name AS caller, c.name AS col"
            )
            assert [(str(r["caller"]).lower(), r["col"]) for r in rows] == [
                (method, "email")
            ]


def test_forward_migrations_replay_in_dependency_order(tmp_path: Path) -> None:
    files = {
        "versions/a.py": """revision = 'last'
down_revision = 'first'
def upgrade():
    op.alter_column('users', 'mail', new_column_name='email')
    op.add_column('users', sa.Column('id', sa.Integer(), primary_key=True))
    op.drop_column('users', 'unused')
def downgrade():
    op.drop_table('users')
""",
        "versions/z.py": """revision: str = 'first'
def upgrade():
    op.create_table('users',sa.Column('mail',sa.String()),sa.Column('unused',sa.Integer()))
""",
        "orders/migrations/0001_first.py": """class Migration(migrations.Migration):
    operations = [
        migrations.CreateModel(name='Order', fields=[('code',models.CharField())], options={'db_table':'orders'}),
    ]
""",
        "orders/migrations/0002_change.py": """class Migration(migrations.Migration):
    dependencies = [('orders','0001_first')]
    operations = [
        migrations.RenameField(model_name='order',old_name='code',new_name='title'),
        migrations.AddField(model_name='order',name='amount',field=models.IntegerField()),
        migrations.AlterField(model_name='order',name='amount',field=models.FloatField()),
    ]
""",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=files)
        assert db.fetch_all(
            "MATCH (t:Table)-[:HAS_COLUMN]->(c:Column) "
            "RETURN t.name AS tbl, c.name AS col, c.data_type AS typ ORDER BY tbl, col"
        ) == [
            {"tbl": "orders", "col": "amount", "typ": "float"},
            {"tbl": "orders", "col": "title", "typ": "text"},
            {"tbl": "users", "col": "email", "typ": "text"},
            {"tbl": "users", "col": "id", "typ": "integer"},
        ]


def test_prisma_drizzle_knex_and_rails(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_typescript")
    pytest.importorskip("tree_sitter_javascript")
    files = {
        "schema.prisma": """model User {
  id Int @id
  email String @map("mail")
  @@map("users")
}
""",
        "models.ts": """export const books=pgTable("books", {
  title: text("title").notNull(),
  id: serial("id").primaryKey(),
});
export async function find() {
  return prisma.user.findMany({select: {email: true}});
}
""",
        "migrations/1_add.js": """exports.up = knex => knex.schema.createTable("account", t => {
    t.integer("id").primary();
    t.string("login").notNullable();
});
exports.down = knex => knex.schema.dropTable("account");
""",
        "db/schema.rb": """ActiveRecord::Schema.define do
  create_table "customers", force: :cascade do |t|
    t.string "address", null: false
    t.index ["address"]
  end
end
""",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=files)
        rows = db.fetch_all(
            "MATCH (t:Table)-[:HAS_COLUMN]->(c:Column) RETURN t.name AS tbl,c.name AS col"
        )
        assert {(r["tbl"], r["col"]) for r in rows} == {
            ("users", "id"),
            ("users", "mail"),
            ("books", "id"),
            ("books", "title"),
            ("account", "login"),
            ("account", "id"),
            ("customers", "address"),
            ("customers", "id"),
        }
        assert db.fetch_all(
            "MATCH (f)-[:READS_COLUMN]->(c:Column) RETURN f.name AS f,c.name AS col"
        ) == [{"f": "find", "col": "mail"}]


def test_jpa_joins_and_physical_names_need_evidence(tmp_path: Path) -> None:
    pytest.importorskip("tree_sitter_java")
    pytest.importorskip("tree_sitter_sql")
    files = {
        "V1__users.sql": "CREATE TABLE users (id BIGINT, team_id BIGINT, first_name TEXT, last_name TEXT, email TEXT, email_address TEXT);",
        "User.java": """@Entity @Table(name="users")
class User {
   @Id Long id;
   @ManyToOne @JoinColumn(name="team_id") Team team;
   String firstName;
   @Column(name="surname") String lastName;
   @Column(name="email") String emailAddress;
   void update(User u, Team t) {
       u.setTeam(t);
       u.setFirstName("one");
       u.setLastName("two");
       u.setEmailAddress("mail");
   }
}
""",
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=files)
        assert db.fetch_all(
            "MATCH (f)-[:WRITES_COLUMN]->(c) RETURN c.name AS col ORDER BY col"
        ) == [{"col": "email"}, {"col": "first_name"}, {"col": "team_id"}]


def test_sqlalchemy_typed_fields_even_without_assignment(tmp_path: Path) -> None:
    files = {
        "user.py": """class Customer(Base):
    id: Mapped[int] = mapped_column(primary_key=True)
    send_to: Mapped[str | None] = mapped_column("email")
    title: Mapped[str]
    other: ClassVar[str]
def read(user: Customer):
    return user.title
"""
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=files)
        assert db.fetch_all(
            "MATCH (n:Table) RETURN n.name AS name,n.source_kind AS kind"
        ) == [{"name": "customer", "kind": "inferred"}]
        assert db.fetch_all(
            "MATCH (n:Column) RETURN n.name AS name,n.data_type AS dt, n.nullable AS optional ORDER BY name"
        ) == [
            {"name": "email", "dt": "text", "optional": True},
            {"name": "id", "dt": "integer", "optional": False},
            {"name": "title", "dt": "text", "optional": False},
        ]


def test_django_queryset_must_have_an_unambiguous_model(tmp_path: Path) -> None:
    files = {
        "shop/models.py": """class Customers(models.QuerySet):
    def active(self):
        return self.filter(enabled=True)
    def newest(self):
        return self.active().order_by('-created')

class Common(models.QuerySet):
    def promote(self):
        return self.update(enabled=True)

class Customer(models.Model):
    enabled = models.BooleanField()
    created = models.DateTimeField()
    objects = Customers.as_manager()
    common = Common.as_manager()

class Staff(models.Model):
    enabled = models.BooleanField()
    objects = Common.as_manager()
"""
    }
    with _db(tmp_path) as db:
        _build(tmp_path / "api", db, files=files)
        assert db.fetch_all(
            "MATCH (f)-[:READS_COLUMN|WRITES_COLUMN]->(c) "
            "RETURN f.name AS method,c.name AS col ORDER BY method"
        ) == [
            {"method": "active", "col": "enabled"},
            {"method": "newest", "col": "created"},
        ]
