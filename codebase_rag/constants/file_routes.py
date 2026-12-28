"""Framework evidence and route conventions for file-based routing."""

import re
from enum import StrEnum


class Framework(StrEnum):
    NEXT = "next"
    SVELTE = "svelte"
    NUXT = "nuxt"
    REMIX = "remix"
    ASTRO = "astro"


DEPENDENCIES = {
    Framework.NEXT: {"next"},
    Framework.SVELTE: {"@sveltejs/kit"},
    Framework.NUXT: {"nuxt", "nitropack"},
    Framework.REMIX: {"@remix-run/dev", "@remix-run/react", "@remix-run/node"},
    Framework.ASTRO: {"astro"},
}
CONFIG_SUFFIXES = (
    ".config.js",
    ".config.mjs",
    ".config.ts",
    ".config.cjs",
    ".config.mts",
)
CONFIG_LIMIT = 2 * 1024 * 1024
BASE_PATH = "basePath"
MODULE_EXPORTS = "module.exports"
DEFAULT = "default"
TYPE_ONLY = "type"
APP = "app"
SRC = "src"
API = "api"
PAGES = "pages"
SVELTE_ROUTES = ("src", "routes")
NUXT_ROUTES = ("server", "api")
REMIX_ROUTES = ("app", "routes")
ASTRO_ROUTES = ("src", "pages")
ROUTE = "route"
SVELTE_SERVER = "+server"
INDEX = "index"
REMIX_METHODS = {"loader": ("GET",), "action": ("POST", "PUT", "PATCH", "DELETE")}
GROUP = re.compile(r"\([^/()]+\)")
PARAMETER = re.compile(r"\[([\w-]+)(?:=[\w-]+)?\]")
CATCH_ALL = re.compile(r"\[\.\.\.([\w-]+)\]")
OPTIONAL_CATCH_ALL = re.compile(r"\[\[\.\.\.([\w-]+)\]\]")
OPTIONAL_PARAMETER = re.compile(r"\[\[([\w-]+)(?:=[\w-]+)?\]\]")
MAX_ROUTE_VARIANTS = 64
ROUTE_CONFIGS = frozenset(
    framework + suffix for framework in Framework for suffix in CONFIG_SUFFIXES
)
