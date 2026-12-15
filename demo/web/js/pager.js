// UI1: the paged layout. Each section of <main> is one full-screen page; only the current page
// is shown (the others are hidden with visibility / opacity / pointer-events from app.css, never
// removed: every id stays in the DOM and every session keeps running).
//
// Navigation: wheel / trackpad (one page per gesture; a tall page scrolls first), keys (arrows,
// Page Up / Page Down, Home / End; never while a text field or a button has the focus, or while
// a Try-it take runs), the page rail, touch swipes, in-page links, and the URL hash (#page-3),
// with back / forward. Space keeps its job in app.js (pause the screen).
//
// The page turn is pure CSS (app.css, body.paged): the old page turns away about its edge while
// the new one fades in; with reduced motion, or without 3D transforms, a short cross-fade only.
// A new turn during a turn finishes the running one at once, so no page is left half turned.
//
// The slim header (in the sticky top bar) copies the source stamp and the received safety state
// as text: it shows what the page already shows, read only. This module decides nothing.

const LOCK_MS = 700;          // one page per wheel gesture
const QUIET_MS = 250;         // wheel events closer than this belong to the same gesture (inertia)
const EDGE_GRACE_MS = 300;    // an inner scroll that reaches its edge does not turn the page
const MIN_WHEEL_DELTA = 4;    // trackpad jitter is not a gesture
const SWIPE_MIN = 50;         // touch: the shortest swipe that turns a page
const SWIPE_MAX_MS = 900;
const LEAVE_MS = 550;         // the turn lasts 500 ms (200 ms with reduced motion); clean up after
const KEY_STEP = 0.2;         // arrow keys scroll a tall page by this share of its height
const PAGE_STEP = 0.9;        // Page Up / Page Down

// "#page-3" -> 2; "#voice-map" (a page id) -> its index; anything else -> -1
export function pageFromHash(hash, ids) {
  const h = String(hash || "").replace(/^#/, "");
  const m = /^page-(\d+)$/.exec(h);
  if (m) {
    const n = Number(m[1]);
    return n >= 1 && n <= ids.length ? n - 1 : -1;
  }
  return h ? ids.indexOf(h) : -1;
}

export function pageHash(index) {
  return `#page-${index + 1}`;
}

// UI2: the page shown when the URL names none: the live-checking page (the one holding the
// microphone and WAV upload controls, #live-input); the first page when there is no such page
export const LANDING_ID = "live-input";

export function startIndex(hash, ids, landing) {
  const k = pageFromHash(hash, ids);
  if (k >= 0) return k;
  return landing >= 0 && landing < ids.length ? landing : 0;
}

// the page index a step lands on, or -1 when there is no such page (no wrap-around)
export function stepIndex(index, step, n) {
  const k = index + step;
  return k >= 0 && k < n ? k : -1;
}

function isTyping(el) {
  if (!el) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || tag === "BUTTON" || el.isContentEditable === true;
}

export function initPager(doc, opts = {}) {
  const win = doc.defaultView;
  const main = doc.querySelector("main");
  if (!main || !win) return null;
  const pages = Array.from(main.children).filter((el) => el.tagName === "SECTION" && el.id);
  if (!pages.length) return null;
  const ids = pages.map((p) => p.id);
  const rail = doc.getElementById("page-rail");
  const railButtons = rail ? Array.from(rail.querySelectorAll("button[data-page]")) : [];
  const onShow = typeof opts.onShow === "function" ? opts.onShow : () => {};
  const reduced = win.matchMedia("(prefers-reduced-motion: reduce)");

  let cur = -1;
  let leaving = null;      // the page turning away, while it turns
  let leaveTimer = null;
  let lockUntil = 0;       // wheel: no new turn before this time
  let lastNative = -Infinity;  // wheel: the last event left to the browser to scroll a tall page
  let touch = null;

  // ---------------------------------------------------------------- showing a page
  function snap(page) {
    // finish any running transition of this page at once (see app.css [data-instant])
    page.dataset.instant = "true";
    void page.offsetWidth;  // apply the end values now
    delete page.dataset.instant;
  }

  function endLeave() {
    if (!leaving) return;
    const p = leaving;
    leaving = null;
    win.clearTimeout(leaveTimer);
    p.removeEventListener("transitionend", onLeaveEnd);
    snap(p);
    delete p.dataset.pageState;
    delete p.dataset.dir;
  }

  function onLeaveEnd(e) {
    if (e.target === leaving && e.propertyName === "opacity") endLeave();
  }

  function markRail() {
    for (const b of railButtons) {
      if (b.dataset.page === ids[cur]) b.setAttribute("aria-current", "page");
      else b.removeAttribute("aria-current");
    }
  }

  function syncHash(push) {
    const want = pageHash(cur);
    if (win.location.hash === want) return;
    if (push) win.history.pushState(null, "", want);
    else win.history.replaceState(null, "", want);
  }

  // show page `index`; `push`: a new history entry (user navigation), false for back / forward
  function show(index, push) {
    if (index < 0 || index >= pages.length) return false;
    if (index === cur) { syncHash(push); return true; }
    endLeave();  // navigating mid-turn: the running turn ends now
    const old = cur >= 0 ? pages[cur] : null;
    const next = pages[index];
    const focusInOld = old && (old.contains(doc.activeElement) || (rail && rail.contains(doc.activeElement))
      || doc.activeElement === doc.body || doc.activeElement === null);
    if (old) {
      snap(old);  // a page still fading in is complete before it turns away
      old.dataset.dir = index > cur ? "next" : "back";
      old.dataset.pageState = "leaving";
      leaving = old;
      old.addEventListener("transitionend", onLeaveEnd);
      leaveTimer = win.setTimeout(endLeave, LEAVE_MS);
    } else {
      next.dataset.instant = "true";  // the first page appears without a turn
    }
    next.dataset.pageState = "active";  // the page keeps its own scroll position
    if (!old) { void next.offsetWidth; delete next.dataset.instant; }
    cur = index;
    markRail();
    syncHash(push);
    if (focusInOld) next.focus({ preventScroll: true });
    onShow(ids[cur]);
    return true;
  }

  // ---------------------------------------------------------------- scrolling inside a page
  function canScroll(el, dir, vertical) {
    const style = win.getComputedStyle(el);
    if (!/(auto|scroll)/.test(vertical ? style.overflowY : style.overflowX)) return false;
    if (vertical) return dir > 0 ? el.scrollTop + el.clientHeight < el.scrollHeight - 1 : el.scrollTop > 0;
    return dir > 0 ? el.scrollLeft + el.clientWidth < el.scrollWidth - 1 : el.scrollLeft > 0;
  }

  // can the target, or any box between it and the current page (the page included), scroll that way?
  function chainCanScroll(target, dir, vertical) {
    const page = pages[cur];
    let el = target && page.contains(target) ? target : page;
    while (el) {
      if (el.nodeType === 1 && canScroll(el, dir, vertical)) return true;
      if (el === page) return false;
      el = el.parentElement;
    }
    return false;
  }

  // ---------------------------------------------------------------- wheel / trackpad
  function onWheel(e) {
    if (e.ctrlKey || e.defaultPrevented) return;  // ctrl + wheel is the browser's zoom
    if (!main.contains(e.target)) return;
    const vertical = Math.abs(e.deltaY) >= Math.abs(e.deltaX);
    const d = vertical ? e.deltaY : e.deltaX;
    if (d === 0) return;
    const dir = d > 0 ? 1 : -1;
    const now = win.performance.now();
    if (now < lockUntil) {  // the rest of the gesture that turned the page (inertia included)
      e.preventDefault();
      lockUntil = Math.max(lockUntil, now + QUIET_MS);
      return;
    }
    if (chainCanScroll(e.target, dir, vertical)) {  // a tall page (or a box in it) scrolls first
      lastNative = now;
      return;
    }
    e.preventDefault();
    if (now - lastNative < EDGE_GRACE_MS) {  // the same gesture reached the edge: wait for a new one
      lastNative = now;
      return;
    }
    if (e.deltaMode === 0 && Math.abs(d) < MIN_WHEEL_DELTA) return;
    const k = stepIndex(cur, dir, pages.length);
    lockUntil = now + LOCK_MS;
    if (k >= 0) show(k, true);
  }

  // ---------------------------------------------------------------- keys
  function tryItRunning() {
    const stop = doc.getElementById("try-stop");
    const box = doc.getElementById("try-it");
    return Boolean((stop && !stop.disabled) || (box && box.contains(doc.activeElement)));
  }

  function scrollStep(dir, share) {
    const page = pages[cur];
    if (!canScroll(page, dir, true)) return false;
    page.scrollBy({ top: dir * page.clientHeight * share, behavior: reduced.matches ? "auto" : "smooth" });
    return true;
  }

  function onKey(e) {
    if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
    if (isTyping(e.target) || isTyping(doc.activeElement) || tryItRunning()) return;
    const help = doc.getElementById("help");
    if (help && !help.hidden && help.contains(doc.activeElement)) return;
    let k = -1;
    if (e.key === "ArrowDown" || e.key === "PageDown") {
      e.preventDefault();
      if (scrollStep(1, e.key === "PageDown" ? PAGE_STEP : KEY_STEP)) return;
      k = stepIndex(cur, 1, pages.length);
    } else if (e.key === "ArrowUp" || e.key === "PageUp") {
      e.preventDefault();
      if (scrollStep(-1, e.key === "PageUp" ? PAGE_STEP : KEY_STEP)) return;
      k = stepIndex(cur, -1, pages.length);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      k = stepIndex(cur, 1, pages.length);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      k = stepIndex(cur, -1, pages.length);
    } else if (e.key === "Home") {
      e.preventDefault();
      k = 0;
    } else if (e.key === "End") {
      e.preventDefault();
      k = pages.length - 1;
    } else {
      return;
    }
    if (k >= 0) show(k, true);
  }

  // ---------------------------------------------------------------- touch
  function onTouchStart(e) {
    if (e.touches.length !== 1 || !main.contains(e.target)) { touch = null; return; }
    const t = e.touches[0];
    touch = {
      x: t.clientX, y: t.clientY, at: win.performance.now(), target: e.target,
      down: chainCanScroll(e.target, 1, true), up: chainCanScroll(e.target, -1, true),
      right: chainCanScroll(e.target, 1, false), left: chainCanScroll(e.target, -1, false),
    };
  }

  function onTouchEnd(e) {
    if (!touch || e.changedTouches.length !== 1) { touch = null; return; }
    const t = e.changedTouches[0];
    const s = touch;
    touch = null;
    if (win.performance.now() - s.at > SWIPE_MAX_MS) return;
    const dx = s.x - t.clientX;
    const dy = s.y - t.clientY;
    let dir = 0;
    if (Math.abs(dy) >= SWIPE_MIN && Math.abs(dy) > Math.abs(dx)) {
      dir = dy > 0 ? 1 : -1;  // a swipe up shows the next page
      if ((dir > 0 && s.down) || (dir < 0 && s.up)) return;  // that swipe scrolled the page
    } else if (Math.abs(dx) >= SWIPE_MIN && Math.abs(dx) > Math.abs(dy)) {
      dir = dx > 0 ? 1 : -1;  // a swipe left shows the next page
      if ((dir > 0 && s.right) || (dir < 0 && s.left)) return;
    }
    const k = dir ? stepIndex(cur, dir, pages.length) : -1;
    if (k >= 0) show(k, true);
  }

  // ---------------------------------------------------------------- links, rail, history
  function onClick(e) {
    const b = e.target && e.target.closest ? e.target.closest("#page-rail button[data-page]") : null;
    if (b) {
      show(ids.indexOf(b.dataset.page), true);
      return;
    }
    const a = e.target && e.target.closest ? e.target.closest('a[href^="#"]') : null;
    if (!a) return;
    const href = a.getAttribute("href");
    let k = pageFromHash(href, ids);
    if (k < 0) {  // a link to an element inside a page: show that page
      const el = doc.getElementById(href.slice(1));
      const page = el ? pages.find((p) => p.contains(el)) : null;
      k = page ? pages.indexOf(page) : -1;
    }
    if (k < 0) return;
    e.preventDefault();
    show(k, true);
  }

  const liveInput = doc.getElementById(LANDING_ID);
  const landing = liveInput ? pages.findIndex((p) => p.contains(liveInput)) : -1;

  function fromLocation() {
    show(startIndex(win.location.hash, ids, landing), false);
  }

  // ---------------------------------------------------------------- the slim header (copies only)
  function mirror(fromId, toId, attrs) {
    const from = doc.getElementById(fromId);
    const to = doc.getElementById(toId);
    if (!from || !to) return;
    const copy = () => {
      if (to.textContent !== from.textContent) to.textContent = from.textContent;
      for (const [src, dst] of attrs) {
        const v = from.getAttribute(src);
        if (v === null) to.removeAttribute(dst);
        else if (to.getAttribute(dst) !== v) to.setAttribute(dst, v);
      }
    };
    copy();
    new win.MutationObserver(copy).observe(from, {
      childList: true, characterData: true, subtree: true, attributes: true,
      attributeFilter: attrs.map(([src]) => src),
    });
  }

  function mirrorSignal() {
    const line = doc.getElementById("statusline");
    const hdr = doc.getElementById("hdr");
    if (!line || !hdr) return;
    const copy = () => { hdr.dataset.signal = line.dataset.signal === "true" ? "true" : "false"; };
    copy();
    new win.MutationObserver(copy).observe(line, { attributes: true, attributeFilter: ["data-signal"] });
  }

  // ---------------------------------------------------------------- start
  doc.body.classList.add("paged");
  for (const p of pages) {
    p.classList.add("page");
    p.tabIndex = -1;  // the shown page takes the focus, so the keys keep working after a rail click
  }
  mirror("stamp", "hdr-stamp", [["data-kind", "data-kind"], ["title", "title"]]);
  mirror("sb-state", "hdr-state", []);
  mirrorSignal();
  fromLocation();
  doc.addEventListener("wheel", onWheel, { passive: false });
  doc.addEventListener("keydown", onKey);
  doc.addEventListener("touchstart", onTouchStart, { passive: true });
  doc.addEventListener("touchend", onTouchEnd, { passive: true });
  doc.addEventListener("click", onClick);
  win.addEventListener("popstate", fromLocation);
  win.addEventListener("hashchange", fromLocation);

  return {
    ids,
    current: () => ids[cur],
    // show the page with this id (keys 1-7, E, M in app.js); false when the id is not a page
    goTo(id) {
      const k = ids.indexOf(id);
      return k >= 0 ? show(k, true) : false;
    },
    next: () => show(stepIndex(cur, 1, pages.length), true),
    prev: () => show(stepIndex(cur, -1, pages.length), true),
  };
}
