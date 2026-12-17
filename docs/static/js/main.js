// Copy-BibTeX button. The page works without JavaScript; this only adds the copy action.
(function () {
  var btn = document.getElementById('copy-bibtex');
  var src = document.getElementById('bibtex');
  if (!btn || !src) return;
  btn.addEventListener('click', function () {
    var text = src.textContent;
    var done = function () { btn.textContent = 'Copied'; setTimeout(function () { btn.textContent = 'Copy'; }, 1800); };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done, function () { btn.textContent = 'Select the text to copy'; });
    } else {
      var r = document.createRange(); r.selectNodeContents(src);
      var s = window.getSelection(); s.removeAllRanges(); s.addRange(r);
      try { document.execCommand('copy'); done(); } catch (e) { btn.textContent = 'Select the text to copy'; }
    }
  });
})();

// Click a figure to enlarge it over the page; click again or press Escape to close.
// Without JavaScript the figures stay plain links to the full-size files.
(function () {
  var box = null;
  function close() { if (box) { box.remove(); box = null; document.removeEventListener('keydown', onKey); } }
  function onKey(e) { if (e.key === 'Escape') close(); }
  function open(img) {
    close();
    box = document.createElement('div'); box.className = 'scalar-lightbox';
    box.setAttribute('role', 'dialog'); box.setAttribute('aria-label', 'Enlarged figure');
    var big = document.createElement('img'); big.src = img.currentSrc || img.src; big.alt = img.alt;
    box.appendChild(big); box.addEventListener('click', close);
    document.body.appendChild(box); document.addEventListener('keydown', onKey);
  }
  document.querySelectorAll('figure.scalar-figure img').forEach(function (img) {
    var target = img.closest('a') || img;
    target.addEventListener('click', function (e) { e.preventDefault(); open(img); });
  });
})();
