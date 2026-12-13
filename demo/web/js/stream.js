// Connection to the local demo server's /events stream (same origin only), with retry.
// The server replays the whole session from its start on every connect, so the page resets
// on each "meta" (and on "restart").

const RETRY_MS = 2000;

function parse(e, onBad) {
  try {
    return JSON.parse(e.data);
  } catch (err) {
    onBad(`bad event data (${e.type})`);
    return null;
  }
}

// eventsUrl: a URL, or a function returning the URL to use now (a presenter scene change
// reopens the stream on another URL).
// h: {meta, restart, update, end, serverError, conn(state, text), bad(text)}
export function connect(eventsUrl, h) {
  let es = null;
  let ended = false;
  let timer = null;

  function open() {
    timer = null;
    h.conn("connecting", "connecting");
    es = new EventSource(typeof eventsUrl === "function" ? eventsUrl() : eventsUrl);
    es.addEventListener("open", () => h.conn("live", "connected"));
    es.addEventListener("meta", (e) => { const d = parse(e, h.bad); if (d) h.meta(d); });
    es.addEventListener("restart", (e) => { const d = parse(e, h.bad); if (d) h.restart(d); });
    es.addEventListener("update", (e) => { const d = parse(e, h.bad); if (d) h.update(d); });
    es.addEventListener("end", (e) => {
      ended = true;
      es.close();
      h.end(parse(e, h.bad) || {});
    });
    es.addEventListener("error", (e) => {
      if (e.data) { // the server's own "error" event (the session stopped with an error)
        const d = parse(e, h.bad);
        h.serverError(d && d.error ? String(d.error) : "unknown error");
        return;
      }
      if (ended) return;
      h.conn("retrying", "disconnected, retrying");
      if (es.readyState === EventSource.CLOSED && timer === null) {
        es.close();
        timer = setTimeout(open, RETRY_MS);
      }
    });
  }

  open();
  return {
    reopen() {
      if (es) es.close();
      if (timer !== null) clearTimeout(timer);
      ended = false;
      open();
    },
  };
}
