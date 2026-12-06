"use strict";
// #/live: Live is a switch on Explore now (live_explore.js), not a page of its own. This address (old links)
// opens Explore's whole model and switches Live on. Without the helper it says what Live needs.

VIEWS.live = function () {
  if (API.online) {
    newPane().innerHTML = `<p class="dim">Opening Explore with Live on…</p>`;
    setTimeout(() => {
      location.replace("#/model");     // replace: the back button doesn't bounce back here
      if (!(LX.state && LX.state.on) && !LX.busy) lxSwitch(true);
    }, 0);
    return;
  }
  const pane = newPane();
  pane.innerHTML = `<h1>Live</h1>${needsHelper("the model working live")}`;
  showInfo({ key: "model", title: "Live", chip: "live",
    plain: `Live is a switch at the top of Explore. Switched on, it loads the model on your PC and you can ask it something:
      as it writes, every word climbs the model and the parts it really uses light up.` });
};
