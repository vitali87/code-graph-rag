import os


def endpoint():
    return os.getenv("ENDPOINT")


def publish(label, value):
    print(label, value)


def relay():
    value = endpoint()
    publish("address", value)


def safe():
    publish("address", "constant")
