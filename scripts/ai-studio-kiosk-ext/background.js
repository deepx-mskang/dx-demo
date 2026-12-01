// Closes every browser window on a quit key from a page. With no window left the kiosk browser
// exits, and run_ai_studio.sh (waiting on it) stops the studio servers, just like Alt+F4.
chrome.runtime.onMessage.addListener((msg) => {
  if (!msg || msg.type !== "quit") return;
  chrome.windows.getAll({}, (windows) => {
    for (const w of windows) chrome.windows.remove(w.id);
  });
});
