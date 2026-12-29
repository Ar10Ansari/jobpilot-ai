"""Drive the user's real browser through the opencode browser (`browse`), not a Chrome debug port.

`browse execute` runs JavaScript against a Playwright-style `page` in the browser the user
already has open (through the browse extension). This module gives the engine the small part
of Playwright's Python API it uses (page, locator, context) and turns each call into one such
script, so the site adapters work unchanged.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import secrets
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

try:  # adapters catch Playwright's TimeoutError by name; keep that working
    from playwright.sync_api import Error as _PwError
    from playwright.sync_api import TimeoutError as _PwTimeout
except Exception:  # pragma: no cover - playwright is a hard dependency of the engine
    _PwError = Exception  # type: ignore[assignment,misc]
    _PwTimeout = Exception  # type: ignore[assignment,misc]


class BrowseError(_PwError):  # type: ignore[misc,valid-type]
    """A browse call failed (element missing, navigation error, browser not connected)."""


class BrowseTimeoutError(_PwTimeout):  # type: ignore[misc,valid-type]
    """A browse call ran out of time, like Playwright's TimeoutError."""


class BrowseNotReadyError(RuntimeError):
    """browse is not installed, or its extension is not connected to a browser."""


def find_browse_executable(configured: str = "") -> str | None:
    candidates = [
        configured,
        os.environ.get("JOBPILOT_BROWSE_EXE", ""),
        shutil.which("browse") or "",
        str(Path.home() / ".local" / "bin" / ("browse.exe" if os.name == "nt" else "browse")),
    ]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand
    return None


_TAB_LINE_RE = re.compile(r"^tab:\s*(\S+)\s*$", re.M)
_TRANSIENT_RE = re.compile(
    r"stopped answering|may be restarting|reconnecting|could not attach|attaching timed out|"
    r"did not answer within|set up its helpers|extension command timed out|didn't close it within",
    re.I,
)
# browse's own words for a click or key press that never started: the page saw nothing.
_NOT_STARTED_RE = re.compile(
    r"no element matches|invalid selector|can't reach|is on top of it|still moving|keeps moving|is animating|"
    r"has no visible box|document changed while checking|is not editable|is read-only|is disabled|"
    r"is not visible|is hidden|was removed|re-rendering or detaching|matches several elements|"
    r"now matches \d+ elements|ref is stale|outside the viewport|is gone \(|no tab has the id|isn't a browse tab|"
    r"could not attach|attaching timed out|set up its helpers|target page has been closed|"
    r"timed out after \d+ ms waiting for",
    re.I,
)
# Locator methods that can send a form: a click, or a key press such as Enter.
_SUBMITTING_METHODS = frozenset({"click", "dblclick", "tap", "press"})


def _mark_may_submit(exc: BaseException) -> None:
    """Note on the error that it came from a click or key press (see action_may_have_landed)."""
    try:
        exc.may_submit = True  # type: ignore[attr-defined]
    except Exception:
        pass


def action_may_have_landed(exc: BaseException) -> bool:
    """True when a click or key press failed in a way that leaves open whether the page got it.

    browse says so in several ways ("the click was sent, but ...", "was cut off ... it may
    already have run", "did not finish within 25 s: the browser stopped answering"), and a
    lost or unreadable answer means the same. So every failed click counts unless browse's
    message says it never started (no such element, something on top of it, tab not attached).
    The caller must then not repeat the click blindly, and must read the page as its possible
    result. False for reads, waits, navigation, typing, and every error of another driver.
    """
    return bool(getattr(exc, "may_submit", False)) and not _NOT_STARTED_RE.search(str(exc))


# After some idle minutes Chrome answers the first request very slowly, then recovers.
_RETRY_PAUSES = (3.0, 8.0)  # seconds before the second and third attempt of a repeatable call
_IDLE_BEFORE_WAKE = 45.0  # seconds without a call after which an action is preceded by a wake-up read
# Calls that read the page, wait, scroll or navigate: repeating one after a relay hiccup changes
# nothing. Clicks, typing, selecting, uploading and evaluate are not here and are never repeated.
_REPEATABLE_METHODS = frozenset({
    "count", "is_visible", "is_hidden", "is_checked", "is_disabled", "is_enabled", "is_editable", "inner_text",
    "text_content", "get_attribute", "input_value", "all_inner_texts", "all_text_contents", "title", "bounding_box",
    "wait_for", "wait_for_load_state", "wait_for_selector", "scroll_into_view_if_needed", "bring_to_front",
})
_MAX_INLINE_ANSWER = 50000
SIGN_IN_GROUP = "jobpilot-signin"  # tabs opened for the user to sign in; left open on purpose
_group_numbers = itertools.count(1)


class BrowseRunner:
    """Runs one script per call with `browse execute` and returns (tab id, value)."""

    def __init__(self, executable: str = "") -> None:
        exe = find_browse_executable(executable)
        if not exe:
            raise BrowseNotReadyError("The opencode browser (browse) is not installed. Install it, then run `browse status`.")
        self.executable = exe
        self.opened: set[str] = set()
        self.upload_dir: Path | None = None  # staged resume copies, removed when the session ends
        # Every tab this runner opens carries its own group label, so it can tell its tabs from
        # the user's and other agents', and close all of them (their pop-ups too) in one go.
        self.group = f"jobpilot-{os.getpid()}-{next(_group_numbers)}"
        self.keep_open = False
        self.kept: set[str] = set()  # single tabs left open for the user (a filled form waits there)
        self.tab_names: dict[str, str] = {}
        self.last_ok = time.monotonic()

    def _tabs(self, *args: str) -> dict[str, Any]:
        try:
            proc = subprocess.run(
                [self.executable, "tabs", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60
            )
        except subprocess.TimeoutExpired as exc:
            raise BrowseError("browse tabs did not answer within 60 s") from exc
        try:
            data = json.loads(proc.stdout or "{}")
        except json.JSONDecodeError:
            data = {}
        if proc.returncode != 0 or not isinstance(data, dict):
            raise BrowseError(((proc.stdout or "") + (proc.stderr or "")).strip()[:400] or "browse tabs failed")
        return data

    def new_tab(self, url: str = "about:blank") -> str:
        """Open a tab in this runner's group and return its id."""
        # A chosen id lets the tab be marked keep-open later, and makes a retry reuse the tab.
        # It must be unique for good: browse hands back any open tab that already has the id,
        # and sign-in tabs of an earlier `login` run share this group and are still open.
        name = f"jobpilot-{os.getpid()}-{secrets.token_hex(3)}-{next(_group_numbers)}"
        args = ["--action", "new", "--url", url, "--group", self.group, "--id", name]
        if self.keep_open:
            args.append("--keepOpen")
        tab = ""
        for pause in (*_RETRY_PAUSES, None):
            try:
                # The same chosen id on every attempt: if an earlier one half-worked, browse
                # hands back that tab instead of opening a second one.
                tab = str(self._tabs(*args).get("tab") or "")
                break
            except BrowseError as exc:
                if pause is None or not _TRANSIENT_RE.search(str(exc)):
                    raise
                time.sleep(pause)
        if not tab:
            raise BrowseError("browse opened no tab")
        self.last_ok = time.monotonic()
        self.opened.add(tab)
        self.tab_names[tab] = name
        return tab

    def keep_tabs_open(self) -> None:
        """Stop browse from closing this runner's tabs as idle (a captcha the user still has to clear)."""
        if not self.tab_names:
            return
        try:
            listed = {str(tab.get("id") or "") for tab in self.list_tabs(retry=False)}
        except (BrowseError, OSError, subprocess.SubprocessError):
            return  # cannot tell which tabs still exist, and asking for a closed one would open a blank tab
        for name in list(self.tab_names.values()):
            if name not in listed:
                continue  # closed since (by the engine or by hand)
            try:
                self._tabs("--action", "new", "--id", name, "--keepOpen")
            except (BrowseError, OSError, subprocess.SubprocessError):
                pass

    def keep_tabs(self, before: set[str], tab: str) -> None:
        """Leave `tab`, and every tab of this session that is not in `before`, open for the user.

        `before` holds the tabs that were open when the job started, so what is left is the job's
        own tab and the pop-ups it opened, such as the employer's form.
        """
        try:
            listed = [t for t in self.list_tabs(retry=False) if t.get("group") == self.group]
        except (BrowseError, OSError, subprocess.SubprocessError):
            listed = []
        keep = ({str(t.get("tab") or "") for t in listed} | self.opened | {str(tab)}) - before - {""}
        self.kept |= keep
        self.opened -= keep
        for item in listed:
            if str(item.get("tab") or "") in keep and item.get("id"):
                try:  # exempt from browse's idle clean-up too
                    self._tabs("--action", "new", "--id", str(item["id"]), "--keepOpen")
                except (BrowseError, OSError, subprocess.SubprocessError):
                    pass

    def close_group_except_kept(self) -> None:
        """Close this session's tabs one by one, so that the kept ones survive."""
        try:
            listed = [t for t in self.list_tabs() if t.get("group") == self.group]
        except (BrowseError, OSError, subprocess.SubprocessError):
            return  # cannot tell them apart: better a tab too many than a lost form
        for item in listed:
            tab = str(item.get("tab") or "")
            if tab and tab not in self.kept:
                self.close_tab(tab)

    def close_tab(self, tab: str) -> None:
        try:
            self._tabs("--action", "close", "--tab", str(tab))
        except (BrowseError, OSError, subprocess.SubprocessError):
            pass

    def list_tabs(self, retry: bool = True) -> list[dict[str, Any]]:
        """The tabs browse knows. Listing changes nothing, so a relay hiccup is retried."""
        for pause in ((*_RETRY_PAUSES, None) if retry else (None,)):
            try:
                return list(self._tabs().get("tabs") or [])
            except BrowseError as exc:
                if pause is None or not _TRANSIENT_RE.search(str(exc)):
                    raise
                time.sleep(pause)
        raise AssertionError("unreachable")

    def close_group(self) -> None:
        try:
            self._tabs("--action", "close", "--group", self.group)
        except (BrowseError, OSError, subprocess.SubprocessError):
            pass

    def status(self) -> dict[str, Any]:
        proc = subprocess.run([self.executable, "status", "--json"], capture_output=True, text=True, encoding="utf-8", timeout=30)
        try:
            return json.loads(proc.stdout or "{}")
        except json.JSONDecodeError:
            return {}

    def run(self, code: str, tab: Any = None, timeout_ms: int = 60000, repeatable: bool = False) -> tuple[str, Any]:
        """Run an async function body. Returns the tab it ended in and its JSON value.

        A repeatable call (a read, a wait, a navigation) is tried once more when the relay drops
        out for a moment. A call that acts (click, fill, press, upload) is never repeated: the
        first attempt may have gone through, and a second click could submit a form twice.
        """
        if not repeatable and tab not in (None, "") and time.monotonic() - self.last_ok > _IDLE_BEFORE_WAKE:
            self._wake(tab)  # so that the action itself is not the request a sleepy browser drops
        if not repeatable:
            value = self._run_once(code, tab, timeout_ms)
            self.last_ok = time.monotonic()
            return value
        for pause in (*_RETRY_PAUSES, None):
            try:
                value = self._run_once(code, tab, timeout_ms)
                self.last_ok = time.monotonic()
                return value
            except BrowseError as exc:
                if pause is None or not _TRANSIENT_RE.search(str(exc)):
                    raise
                time.sleep(pause)
        raise AssertionError("unreachable")

    def _wake(self, tab: Any) -> None:
        """A harmless read, retried, to get a browser that has been idle answering again."""
        try:
            self.run("return 1;", tab=tab, timeout_ms=30000, repeatable=True)
        except (BrowseError, BrowseTimeoutError):
            pass  # the action that follows reports the real state

    def _run_once(self, code: str, tab: Any, timeout_ms: int) -> tuple[str, Any]:
        # browse cuts an answer longer than about 100,000 characters, so a long one (a page's whole
        # text, the agent's element list) travels through a file in browse's own file root instead.
        spill = f"jobpilot-answer-{os.getpid()}-{next(_group_numbers)}.json"
        script = (
            f"const __v = await (async () => {{\n{code}\n}})();\n"
            "const __s = JSON.stringify({ v: __v === undefined ? null : __v });\n"
            f"if (__s.length <= {_MAX_INLINE_ANSWER}) return JSON.parse(__s);\n"
            f"await files.write({js(spill)}, __s);\n"
            f"return {{ f: files.path({js(spill)}) }};"
        )
        cmd = [self.executable, "execute", "--file", "-", "--timeoutMs", str(int(timeout_ms))]
        if tab not in (None, ""):
            cmd += ["--tab", str(tab)]
        try:
            proc = subprocess.run(
                cmd, input=script, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout_ms / 1000 + 30,
            )
        except subprocess.TimeoutExpired as exc:
            raise BrowseTimeoutError(f"Timeout {timeout_ms}ms exceeded waiting for browse to answer") from exc
        out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
        m = _TAB_LINE_RE.search(out)
        tab_id = m.group(1) if m else (str(tab) if tab not in (None, "") else "")
        if proc.returncode != 0:
            detail = _TAB_LINE_RE.sub("", out).strip()[:600]
            if "TimeoutError" in detail or "Timeout " in detail:
                raise BrowseTimeoutError(detail)
            raise BrowseError(detail or f"browse exited with code {proc.returncode}")
        body = out[m.end():] if m else out
        start = body.find("{")
        try:
            payload, _ = json.JSONDecoder().raw_decode(body[start:]) if start >= 0 else (None, 0)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict) and "f" in payload:
            spilled = Path(str(payload["f"]).replace("\\\\?\\", ""))
            try:
                payload = json.loads(spilled.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise BrowseError(f"Could not read a long answer from browse: {exc}") from exc
            finally:
                spilled.unlink(missing_ok=True)
        if not isinstance(payload, dict) or "v" not in payload:
            # Never hand back None for an answer that could not be read: None means "no value".
            raise BrowseError(f"Unreadable answer from browse: {body.strip()[:200]!r}")
        return tab_id, payload["v"]


def js(value: Any) -> str:
    """A Python value as a JavaScript literal."""
    return json.dumps(value, ensure_ascii=False)


_JS_NAMES = {
    "inner_html": "innerHTML", "wait_for_url": "waitForURL", "set_extra_http_headers": "setExtraHTTPHeaders",
    "query_selector": "$", "query_selector_all": "$$", "eval_on_selector": "$eval",
}


def camel(name: str) -> str:
    if name in _JS_NAMES:
        return _JS_NAMES[name]
    head, *rest = name.rstrip("_").split("_")
    return head + "".join(part[:1].upper() + part[1:] for part in rest)


def js_options(kwargs: dict[str, Any]) -> str:
    """Python keyword arguments as a Playwright options object ({} when there are none)."""
    opts = {camel(k): v for k, v in kwargs.items() if v is not None}
    return js(opts) if opts else ""


_FUNCTION_RE = re.compile(r"^\s*(?:async\s+)?(?:function\b|\([^)]*\)\s*=>|[A-Za-z_$][\w$]*\s*=>)")


def js_function(expression: str, params: str = "") -> str:
    """Playwright's Python API takes a function or a bare expression as a string; JS needs a function."""
    src = str(expression).strip().rstrip(";").strip()
    return f"({src})" if _FUNCTION_RE.match(src) else f"(({params}) => ({src}))"


def _raw(value: Any) -> str:
    if isinstance(value, BrowseLocator):
        return value._expr
    if isinstance(value, re.Pattern):
        flags = "".join(f for f, bit in (("i", re.I), ("m", re.M), ("s", re.S)) if value.flags & bit)
        return f"new RegExp({js(value.pattern)}, {js(flags)})"
    return js(value)


def js_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    parts = [_raw(a) for a in args]
    opts = ", ".join(f"{camel(k)}: {_raw(v)}" for k, v in kwargs.items() if v is not None)
    if opts:
        parts.append("{" + opts + "}")
    return ", ".join(parts)


# Calls that build another locator instead of talking to the browser.
_CHAIN_METHODS = frozenset({
    "locator", "nth", "filter", "frame_locator", "and_", "or_", "get_by_role", "get_by_text", "get_by_label",
    "get_by_placeholder", "get_by_test_id", "get_by_title", "get_by_alt_text",
})


class BrowseLocator:
    """A lazy Playwright locator: nothing runs until an action or a question is asked of it."""

    def __init__(self, page: BrowsePage, expr: str) -> None:
        self._page = page
        self._expr = expr

    def __repr__(self) -> str:
        return f"<BrowseLocator {self._expr}>"

    @property
    def first(self) -> BrowseLocator:
        return BrowseLocator(self._page, f"{self._expr}.first()")

    @property
    def last(self) -> BrowseLocator:
        return BrowseLocator(self._page, f"{self._expr}.last()")

    @property
    def page(self) -> BrowsePage:
        return self._page

    def all(self) -> list[BrowseLocator]:
        return [self.nth(i) for i in range(int(self.count() or 0))]

    def evaluate(self, expression: str, arg: Any = None, **kwargs: Any) -> Any:
        return self._page._run(f"return await {self._expr}.evaluate({js_function(expression, 'el')}, {js(arg)});", kwargs.get("timeout"))

    def select_option(self, value: Any = None, *, index: Any = None, label: Any = None, **kwargs: Any) -> Any:
        # Python spells the choice as keywords; JavaScript takes (choice, options).
        choice = {"label": label} if label is not None else {"index": index} if index is not None else value
        opts = js_options(kwargs)
        return self._page._run(f"return await {self._expr}.selectOption({js(choice)}{', ' + opts if opts else ''});", kwargs.get("timeout"))

    def set_input_files(self, files: Any, **kwargs: Any) -> None:
        paths = [files] if isinstance(files, (str, Path)) else list(files)
        staged = [self._page._stage_upload(Path(str(p))) for p in paths]
        self._page._run(f"await {self._expr}.setInputFiles({js(staged)}, {js_options(kwargs) or '{}'});", kwargs.get("timeout"))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args: Any, **kwargs: Any) -> Any:
            code = f"{self._expr}.{camel(name)}({js_args(args, kwargs)})"
            if name in _CHAIN_METHODS:
                return BrowseLocator(self._page, code)
            try:
                if name == "click" and self._page._expecting is not None:
                    return self._page._click_expecting(code)
                return self._page._run(f"return await {code};", kwargs.get("timeout"), repeatable=name in _REPEATABLE_METHODS)
            except (BrowseError, BrowseTimeoutError) as exc:
                if name in _SUBMITTING_METHODS:
                    _mark_may_submit(exc)
                raise

        return call


class _Keyboard:
    def __init__(self, page: BrowsePage) -> None:
        self._page = page

    def press(self, key: str, **kwargs: Any) -> None:
        try:
            self._page._run(f"await page.keyboard.press({js_args((key,), kwargs)});")
        except (BrowseError, BrowseTimeoutError) as exc:
            _mark_may_submit(exc)
            raise

    def type(self, text: str, **kwargs: Any) -> None:
        self._page._run(f"await page.keyboard.type({js_args((text,), kwargs)});")


class _Mouse:
    def __init__(self, page: BrowsePage) -> None:
        self._page = page

    def wheel(self, delta_x: float, delta_y: float) -> None:
        self._page._run(f"await page.mouse.wheel({js(delta_x)}, {js(delta_y)});")

    def move(self, x: float, y: float, **kwargs: Any) -> None:
        self._page._run(f"await page.mouse.move({js_args((x, y), kwargs)});")

    def click(self, x: float, y: float, **kwargs: Any) -> None:
        """Click at a point of the viewport. Nothing is scrolled and no element is looked up."""
        try:
            self._page._run(f"await page.mouse.click({js_args((x, y), kwargs)});")
        except (BrowseError, BrowseTimeoutError) as exc:
            _mark_may_submit(exc)
            raise


class BrowseFrame:
    """One frame of a page (the main frame included).

    Each call is a fresh script, so the frame is found again every time: by the address it had
    when listed (and its place among frames sharing that address), falling back to its position.
    A frame that an ad or captcha iframe pushed to another position is still the same frame.
    """

    def __init__(self, page: BrowsePage, index: int, url: str | None = None, nth_with_url: int = 0) -> None:
        self._page = page
        self._url = url or ""
        if index == 0 and url is None:
            self._expr = "page.mainFrame()"
        elif url is None:
            self._expr = f"page.frames()[{index}]"
        else:
            self._expr = (
                f"((fs) => fs.filter(f => f.url() === {js(url)})[{nth_with_url}] || fs[{index}])(page.frames())"
            )

    @property
    def url(self) -> str:
        try:
            self._url = str(self._page._run(f"const f = {self._expr}; return f ? f.url() : '';", repeatable=True) or "") or self._url
        except (BrowseError, BrowseTimeoutError):
            pass  # like Playwright's frame.url, this never raises: the listed address stands
        return self._url

    def locator(self, selector: str, **kwargs: Any) -> BrowseLocator:
        return BrowseLocator(self._page, f"{self._expr}.locator({js_args((selector,), kwargs)})")

    def evaluate(self, expression: str, arg: Any = None) -> Any:
        return self._page._run(f"return await {self._expr}.evaluate({js_function(expression)}, {js(arg)});")


class _ExpectPage:
    """`with context.expect_page() as info: button.click()` - the click and the wait run as one script."""

    def __init__(self, page: BrowsePage, timeout: float) -> None:
        self._page = page
        self.timeout = int(timeout)
        self.popup_tab: str = ""
        self.clicked = False
        self._value: BrowsePage | None = None

    def __enter__(self) -> _ExpectPage:
        self._page._expecting = self
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._page._expecting = None
        if exc_type is None and not self.popup_tab:
            raise BrowseTimeoutError(f"No new tab opened within {self.timeout} ms")

    @property
    def value(self) -> BrowsePage:
        if self._value is None:  # one object per pop-up, as in Playwright: callers compare pages by identity
            self._value = BrowsePage(self._page._runner, self.popup_tab)
            self._value.set_default_timeout(self._page._default_timeout or 15000)
            self._value.set_default_navigation_timeout(self._page._nav_timeout or 20000)
        return self._value


class BrowseContext:
    def __init__(self, page: BrowsePage) -> None:
        self._page = page

    def expect_page(self, timeout: float = 30000, **_kwargs: Any) -> _ExpectPage:
        return _ExpectPage(self._page, timeout)

    def new_page(self) -> BrowsePage:
        return BrowsePage(self._page._runner, "")

    @property
    def pages(self) -> list[BrowsePage]:
        return [self._page]


class BrowsePage:
    """The part of Playwright's Page the engine uses, bound to one browser tab."""

    def __init__(self, runner: BrowseRunner, tab: Any = "") -> None:
        self._runner = runner
        self._tab = str(tab or "")  # "" until the first goto opens a tab
        self._closed = False
        self._last_url = "about:blank"
        self._nav_timeout: float | None = None
        self._default_timeout: float | None = None
        self._expecting: _ExpectPage | None = None
        self.keyboard = _Keyboard(self)
        self.mouse = _Mouse(self)
        self.context = BrowseContext(self)

    def __repr__(self) -> str:
        return f"<BrowsePage tab={self._tab or 'none'}>"

    def _run(self, code: str, timeout: float | None = None, repeatable: bool = False) -> Any:
        prefix = f"page.setDefaultTimeout({int(self._default_timeout)});\n" if self._default_timeout else ""
        budget = int(max(60000, (timeout or self._default_timeout or 0) + 20000))
        if self._closed:
            raise BrowseError("Target page has been closed")
        if not self._tab:
            self._tab = self._runner.new_tab()
        _tab, value = self._runner.run(prefix + code, tab=self._tab, timeout_ms=budget, repeatable=repeatable)
        return value

    def _click_expecting(self, click_code: str) -> None:
        """Click while waiting for the tab the click opens (see _ExpectPage)."""
        exp = self._expecting
        assert exp is not None
        # browse has no "popup" event: a tab the click opens joins context.pages().
        polls = max(1, exp.timeout // 200)
        result = self._run(
            "const known = new Set(context.pages().map(x => x._tab));\n"
            f"await {click_code};\n"
            "let fresh = null;\n"
            f"for (let i = 0; i < {polls} && !fresh; i++) {{\n"
            "  fresh = context.pages().find(x => !known.has(x._tab)) || null;\n"
            "  if (!fresh) await new Promise(r => setTimeout(r, 200));\n"
            "}\n"
            "return {popup: fresh ? String(fresh._tab) : ''};",
            exp.timeout,
        )
        exp.clicked = True
        exp.popup_tab = str((result or {}).get("popup") or "")
        if exp.popup_tab:
            self._runner.opened.add(exp.popup_tab)

    def _stage_upload(self, path: Path) -> str:
        """browse only uploads files from inside its own file root, so copy the file there first."""
        runner = self._runner
        if runner.upload_dir is None:
            root = str(self._run("return files.dir;") or "").replace("\\\\?\\", "")
            runner.upload_dir = Path(root) / f"jobpilot-uploads-{runner.group}"
        runner.upload_dir.mkdir(parents=True, exist_ok=True)
        dest = runner.upload_dir / path.name
        shutil.copy2(path, dest)
        return str(dest)

    def upload_via_chooser(self, selector: str, files: Any, timeout: float | None = None) -> Any:
        """Upload through a control that opens the system file chooser.

        Some sites have no file input to fill: a button (or a menu entry) opens the chooser.
        browse clicks the control `selector` names, catches the chooser and gives it the files.
        Returns what browse reports ({target, files, via, url}). A failure leaves open whether
        the click landed, so it is marked like a failed click and must not be repeated blindly.
        """
        paths = [files] if isinstance(files, (str, Path)) else list(files)
        staged = [self._stage_upload(Path(str(p))) for p in paths]
        try:
            return self._run(f"return await browse.upload({{selector: {js(str(selector))}, files: {js(staged)}}});", timeout)
        except (BrowseError, BrowseTimeoutError) as exc:
            _mark_may_submit(exc)
            raise

    @property
    def url(self) -> str:
        if not self._tab or self._closed:
            return self._last_url
        try:
            self._last_url = str(self._run("return page.url();", repeatable=True) or "") or self._last_url
        except (BrowseError, BrowseTimeoutError):
            pass
        return self._last_url

    def fresh_url(self) -> str:
        """The address the tab shows right now; raises when it cannot be read.

        `url` never raises (as in Playwright) and falls back to the last address read, which
        is fine for logging but not for a verdict such as "signed in".
        """
        self._last_url = str(self._run("return page.url();", repeatable=True) or "")
        return self._last_url

    @property
    def frames(self) -> list[BrowseFrame]:
        urls = [str(u) for u in (self._run("return page.frames().map(f => f.url());", repeatable=True) or [])]
        return [BrowseFrame(self, i, url, urls[:i].count(url)) for i, url in enumerate(urls)]

    @property
    def main_frame(self) -> BrowseFrame:
        return BrowseFrame(self, 0)

    def goto(self, url: str, **kwargs: Any) -> None:
        if kwargs.get("timeout") is None and self._nav_timeout:
            kwargs["timeout"] = self._nav_timeout
        self._run(f"await page.goto({js_args((url,), kwargs)});", kwargs.get("timeout"), repeatable=True)

    def locator(self, selector: str, **kwargs: Any) -> BrowseLocator:
        return BrowseLocator(self, f"page.locator({js_args((selector,), kwargs)})")

    def evaluate(self, expression: str, arg: Any = None) -> Any:
        return self._run(f"return await page.evaluate({js_function(expression)}, {js(arg)});")

    def eval_on_selector_all(self, selector: str, expression: str, arg: Any = None) -> Any:
        return self._run(f"return await page.$$eval({js(selector)}, {js_function(expression, 'els')}, {js(arg)});")

    def wait_for_selector(self, selector: str, **kwargs: Any) -> None:
        self._run(f"await page.waitForSelector({js_args((selector,), kwargs)});", kwargs.get("timeout"), repeatable=True)

    def set_default_timeout(self, timeout: float) -> None:
        self._default_timeout = timeout

    def set_default_navigation_timeout(self, timeout: float) -> None:
        self._nav_timeout = timeout

    def is_closed(self) -> bool:
        return self._closed

    def open_tabs(self) -> set[str]:
        """The tabs this session has open now, apart from this one."""
        return set(self._runner.opened) - {self._tab}

    def keep_open(self, before: set[str]) -> None:
        """Leave this tab, and those opened since `before` was noted, open after the session ends."""
        self._runner.keep_tabs(before, self._tab)

    def close(self, **_kwargs: Any) -> None:
        if self._closed:
            return
        if self._tab:
            self._runner.run("await page.close();", tab=self._tab)
            self._runner.opened.discard(self._tab)
            getattr(self._runner, "tab_names", {}).pop(self._tab, None)
        self._closed = True

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args: Any, **kwargs: Any) -> Any:
            code = f"page.{camel(name)}({js_args(args, kwargs)})"
            if name in _CHAIN_METHODS:
                return BrowseLocator(self, code)
            return self._run(f"return await {code};", kwargs.get("timeout"), repeatable=name in _REPEATABLE_METHODS)

        return call


class BrowseSession:
    """The engine's browser session on the opencode browser: same surface as ChromeCDPSession."""

    def __init__(self, executable: str = "", keep_tabs: bool = False) -> None:
        self._executable = executable
        self.keep_tabs = keep_tabs  # sign-in tabs: left open for the user, in their own group
        self.runner: BrowseRunner | None = None
        self.start_error = ""  # why the last start page did not load, if it did not

    def __enter__(self) -> BrowseSession:
        runner = BrowseRunner(self._executable)
        if not runner.status().get("connected"):
            raise BrowseNotReadyError(
                "The opencode browser is installed but no browser is connected.\n"
                "Open Chrome with the browse extension, then check with:\n  browse status"
            )
        if self.keep_tabs:
            runner.group, runner.keep_open = SIGN_IN_GROUP, True
        self.runner = runner
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        runner, self.runner = self.runner, None
        if runner is None:
            return
        kept = getattr(runner, "kept", None)
        # Forms are submitted (or abandoned) by now, unless one waits for the user: the browser
        # reads the CV from there when Submit is pressed.
        if runner.upload_dir is not None and not kept:
            shutil.rmtree(runner.upload_dir, ignore_errors=True)
            runner.upload_dir = None
        if getattr(exc_type, "__name__", "") == "CaptchaOrBlockError" and not self.keep_tabs:
            self.runner = runner
            self.leave_open()  # the user has to clear the captcha in that very tab
            self.runner = None
        if self.keep_tabs:
            return
        if kept:
            runner.close_group_except_kept()
        else:
            runner.close_group()  # this session's tabs and the pop-ups they opened; nobody else's
        if runner.opened:  # and any pop-up browse filed under another group and left open
            try:
                still_open = {str(tab.get("tab")) for tab in runner.list_tabs(retry=False)}
            except (BrowseError, OSError, subprocess.SubprocessError):
                still_open = set()
            for tab in sorted(runner.opened & still_open):
                runner.close_tab(tab)
        runner.opened.clear()

    def leave_open(self) -> None:
        """Keep this session's tabs after it ends, and exempt them from browse's idle clean-up."""
        self.keep_tabs = True
        if self.runner is not None:
            self.runner.keep_tabs_open()

    def tabs(self) -> list[dict[str, Any]]:
        """This session's own tabs. Never the user's, another agent's, or the sign-in tabs:
        a pop-up takes its opener's group and keep-open flag, so applying from a sign-in tab
        would leave every pop-up open for good."""
        assert self.runner is not None
        return [tab for tab in self.runner.list_tabs() if tab.get("group") == self.runner.group and not tab.get("lent")]

    def get_or_open_tab(self, domain: str, fallback_url: str | None = None, navigate_if_new: bool = True) -> BrowsePage:
        if self.runner is None:
            raise RuntimeError("BrowseSession is not connected")
        wanted = domain.lower()
        for tab in self.tabs():
            if wanted in str(tab.get("url") or "").lower():
                page = BrowsePage(self.runner, tab.get("tab"))
                page._last_url = str(tab.get("url") or "") or page._last_url
                page.set_default_timeout(15000)
                page.set_default_navigation_timeout(20000)
                return page
        page = BrowsePage(self.runner)
        page.set_default_timeout(15000)
        page.set_default_navigation_timeout(20000)
        if navigate_if_new and fallback_url:
            try:
                page.goto(fallback_url, wait_until="domcontentloaded")
            except (BrowseError, BrowseTimeoutError) as exc:
                self.start_error = str(exc).splitlines()[0][:200]
        return page
