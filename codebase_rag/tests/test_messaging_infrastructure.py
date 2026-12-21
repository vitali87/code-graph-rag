"""Broker declarations use the deployment reader and the workspace registry."""

from pathlib import Path

import pytest

from codebase_rag.config import settings
from codebase_rag.tests.test_database_schema import _build, _db
from codebase_rag.tests.test_messaging import _SITES
from codebase_rag.tests.test_messaging_linking import _LINKS
from codebase_rag.workspaces.models import WorkspaceConfig, WorkspaceRepo
from codebase_rag.workspaces.storage import save_workspace, workspaces_dir

_EVENTS = {
    "emit.py": """def produce(body):
    sns.publish(TopicArn="orders",Message=body)
    events.put_events(Entries=[{"EventBusName":"sales","Source":"store","DetailType":"order","Detail":body}])
""",
    "worker.py": """def take(event, context):
    pass

def update(event, context):
    pass

def notice(event,context):
    pass
""",
    "template.yaml": """Resources:
  OrderQueue:
    Type: AWS::SQS::Queue
    Properties:
      QueueName: emails
  Orders:
    Type: AWS::SNS::Topic
    Properties:
      TopicName: orders
  Link:
    Type: AWS::SNS::Subscription
    Properties:
      Protocol: sqs
      TopicArn: !Ref Orders
      Endpoint: !GetAtt OrderQueue.Arn
  Take:
    Type: AWS::Serverless::Function
    Properties:
      Handler: worker.take
      Events:
        OnOrder:
          Type: SQS
          Properties:
            Queue: !GetAtt OrderQueue.Arn
  Update:
    Type: AWS::Lambda::Function
    Properties:
      Handler: worker.update
  Sales:
    Type: AWS::Events::Rule
    Properties:
      EventBusName: sales
      EventPattern:
        source: [store]
        detail-type: [order]
      Targets:
        - Arn: !GetAtt Update.Arn
""",
    "serverless.yml": """service: app
functions:
  notice:
    handler: worker.notice
    events:
      - sns: orders
  missing:
    handler: worker.deleted
    events:
      - sqs: missing
""",
}
_RULES = """bindings:
  - from: sns::orders
    to: sqs::emails
  - from: not-a-broker::orders
    to: sqs::emails
"""
_ROUTE = {"receiver": "sqs::emails", "target": "resource::TOPIC::sns::orders"}


def test_serverless_and_sam_listeners_require_deployment(tmp_path: Path) -> None:
    root = tmp_path / "app"
    with _db(tmp_path) as db:
        _build(root, db, "app", "+io", _EVENTS)
        assert not [s for s in db.fetch_all(_SITES) if s["role"] == "CONSUMES_FROM"]
        _build(root, db, "app", "+io,+deployment", _EVENTS, force=True)
        assert [
            (s["caller"], s["topic"])
            for s in db.fetch_all(_SITES)
            if s["role"] == "CONSUMES_FROM"
        ] == [
            ("app.worker.notice", "resource::TOPIC::sns::orders"),
            ("app.worker.take", "resource::TOPIC::sqs::emails"),
            ("app.worker.update", "resource::TOPIC::eventbridge::sales::store::order"),
        ]
        assert db.fetch_all(_LINKS) == [_ROUTE]


def test_manual_bindings_are_refreshed_without_deployment(tmp_path: Path) -> None:
    root = tmp_path / "app"
    with _db(tmp_path) as db:
        updater = _build(
            root,
            db,
            "app",
            "+io",
            {
                "app.py": _EVENTS["emit.py"]
                + 'def receive():\n    sqs.receive_message(QueueUrl="emails")\n',
                "topics.yaml": _RULES,
            },
        )
        assert db.fetch_all(_LINKS) == [_ROUTE]
        (root / "topics.yaml").write_text("bindings: []\n")
        updater.reingest([root / "topics.yaml"])
        assert not db.fetch_all(_LINKS)


def test_workspace_routes_even_when_source_files_do_not_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "CGR_HOME", tmp_path / "home")
    save_workspace(
        WorkspaceConfig(
            name="store",
            repos=[
                WorkspaceRepo(path=str(tmp_path / project), project_name=project)
                for project in ("inbox", "orders")
            ],
        )
    )
    path = workspaces_dir() / "store" / "topics.yaml"
    path.parent.mkdir()
    path.write_text(_RULES)
    with _db(tmp_path) as db:
        _build(
            tmp_path / "orders", db, "orders", "+io", {"emit.py": _EVENTS["emit.py"]}
        )
        updater = _build(
            tmp_path / "inbox",
            db,
            "inbox",
            "+io",
            {"app.py": 'def receive():\n    sqs.receive_message(QueueUrl="emails")\n'},
        )
        assert db.fetch_all(_LINKS) == [_ROUTE]
        path.write_text("bindings: []\n")
        updater.run()
        assert not db.fetch_all(_LINKS)


def test_sqs_queue_url_matches_only_its_region_and_account(tmp_path: Path) -> None:
    queue = "https://sqs.us-east-2.amazonaws.com/123456789012/emails"
    with _db(tmp_path) as db:
        _build(
            tmp_path / "app",
            db,
            "app",
            "+io,+deployment",
            {
                "worker.py": "def take(event,ctx): pass\n",
                "post.py": f'''def send(sqs,msg):
    sqs.send_message(QueueUrl="{queue}",MessageBody=msg)
    sqs.send_message(QueueUrl="{queue.replace("us-east-2", "us-east-1")}",MessageBody=msg)
    sqs.send_message(QueueUrl="{queue.replace("123456789012", "000000000000")}",MessageBody=msg)
''',
                "serverless.yml": """functions:
  listener:
    handler: worker.take
    events:
      - sqs: arn:aws:sqs:us-east-2:123456789012:emails
""",
            },
        )
        assert db.fetch_all(_LINKS) == [
            {
                "receiver": "sqs::arn:aws:sqs:us-east-2:123456789012:emails",
                "target": f"resource::TOPIC::sqs::{queue}",
            }
        ]


def test_listener_project_does_not_require_a_local_producer(tmp_path: Path) -> None:
    with _db(tmp_path) as db:
        _build(
            tmp_path / "listener",
            db,
            "listener",
            "+io,+deployment",
            {
                "worker.py": "def take(event,ctx): pass\n",
                "serverless.yml": """functions:
  listener:
    handler: worker.take
    events:
      - sqs: inbox
""",
            },
        )
        assert [(row["caller"], row["topic"]) for row in db.fetch_all(_SITES)] == [
            ("listener.worker.take", "resource::TOPIC::sqs::inbox")
        ]
