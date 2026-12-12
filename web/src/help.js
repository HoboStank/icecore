"use strict";
// "Start here": what icecore is, how to start it, the "do you want to run this?" prompt, removing it, privacy.

VIEWS.help = function () {
  const pane = newPane();
  pane.dataset.cols = "0,0,1,1,1";
  pane.innerHTML = `<h1>Start here</h1>
    <p class="lead">icecore lets you look inside an AI model file on your own PC: every layer, every table, the real router picks
      and next-word scores, with real numbers only.</p>
    <div class="card"><h3>What icecore is</h3>
      <p>A small helper program plus these pages. The helper reads your model files (the GGUF files that Ollama, LM Studio and
      llama.cpp use) and your machine, and runs llama.cpp to trace a word through the model. The pages show what it found.</p>
      <p>Every number says where it came from. Hover it: <span class="kd k-read"></span><b>read</b> from the model file,
      <span class="kd k-measured"></span><b>measured</b> on this PC, or <span class="kd k-worked"></span><b>worked out</b> from those,
      with the sum shown. If your PC can't give a number, the page says "${NA_TEXT}" instead of guessing.</p></div>
    <div class="card"><h3>Starting it</h3>
      <p><b>Windows:</b> double-click <code>icecore-windows.bat</code>. <b>Linux:</b> open a terminal in its folder and run
      <code>bash icecore-linux.sh</code>.</p>
      <p>The first run sets up one folder and opens icecore on the building, its home screen. It downloads three things, each checked against its published
      fingerprint (<code>sha256</code>): <code>uv</code> (which brings its own Python), the icecore helper, and the official llama.cpp
      build for your graphics card (NVIDIA, other cards through Vulkan, or CPU only). Later runs just start it. No admin rights needed.</p></div>
    <div class="card"><h3>"Do you want to run this?"</h3>
      <p>Windows may warn you that <code>icecore-windows.bat</code> is from an unknown publisher. That's because it isn't signed:
      signing costs money every year, and icecore is free. The script is short plain text and all of icecore's code is public, so
      you can read it (or ask someone you trust to) and decide for yourself.</p></div>
    <div class="card"><h3>Removing it</h3>
      <p>Everything lives in one folder: <code>%LOCALAPPDATA%\\icecore</code> on Windows, <code>~/.local/share/icecore</code> on Linux.
      Close icecore's window and delete that folder: that's all. Your model files are never moved or changed.</p></div>
    <div class="card"><h3>Nothing leaves your PC</h3>
      <p>The helper only listens on <code>127.0.0.1</code>, so no other computer can reach it. After the first-run downloads it only
      goes online when you click a download button: today only the tapes on <span data-nonum="label">floor 9</span> (public files from Hugging Face, each
      checked against its <code>sha256</code>). It sends no data anywhere: no account, no telemetry. It logs every connection it makes, and the Start
      page shows the count.</p></div>`;
  showInfo({ key: "model", title: "icecore in one minute", chip: "start here",
    plain: `Start it with the script. It opens on the building: local AI as twelve floors, each with its own room. On Start,
      pick one of your models (or add a file). Then explore it
      from the whole model down to one neuron, follow one word through it, see how its numbers are stored, switch Live on and watch it
      work as it writes, and compare your fine-tune with its starting model on Your project.`,
    why: `This version explains <span data-nonum="name">Llama, Qwen 2 / 2.5 / 3 (and the Qwen 3 mixture of experts), Gemma 3, Phi and Qwen4</span>. Any other GGUF opens
      too: every table is shown, and parts icecore can't explain yet say so.`,
    extra: `<h3>Live</h3>
      <p>Live is a switch at the top of Explore. Switch it on and ask the model something: first your question's words, as the
      model reads them, then each word it writes climbs the model, and every layer lights up the experts its router really
      picked for that word. Pause on a word and open a layer,
      its experts or one expert to see what that word did there. Every answer is kept on your PC, so you can replay it, even
      with Live off: the ↻ button next to the switch plays it again with that run's picks, and nothing is loaded.</p>
      <p><b>Why is it slower?</b> To show each router's choice, the engine stops at every router, for every word, so icecore can
      read what it picked. A model with experts writes about half as fast; a model without experts barely slows down. The
      answer is word for word the same either way, and the bar at the bottom shows both speeds, measured on your PC.</p>
      <p><b>Did you know?</b> How words are grouped on the graphics card can change a pick. The card adds the same numbers in a
      different order, and a router's last pick is often a near tie, so it can flip. A replay shows <i>that run's</i> picks;
      Follow one word, which reads the whole text at once, picks differently at about one layer in five for each word. Both
      are real.</p>`,
    buttons: [["Start: your machine", "#/start"], ["Explore", "#/model"]] });
};
