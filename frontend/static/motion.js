/* Gerak dan interaksi halaman. Semua efek mati bila pengguna memilih "kurangi gerakan". */
(function () {
  'use strict';

  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // 1. Bilah kemajuan gulir dan bayangan navbar -------------------------------
  var header = document.querySelector('.site-header');
  var bar = document.querySelector('.scroll-progress');
  var ticking = false;

  function onScroll() {
    ticking = false;
    var max = document.documentElement.scrollHeight - window.innerHeight;
    var p = max > 0 ? Math.min(1, window.scrollY / max) : 0;
    if (bar) bar.style.transform = 'scaleX(' + p.toFixed(4) + ')';
    if (header) header.classList.toggle('is-scrolled', window.scrollY > 8);
  }
  window.addEventListener('scroll', function () {
    if (!ticking) { ticking = true; requestAnimationFrame(onScroll); }
  }, { passive: true });
  window.addEventListener('resize', onScroll);
  onScroll();

  if (reduce || document.body.classList.contains('has-side')) return; // ruang kerja langsung tampil

  // 2. Muncul perlahan saat digulir -------------------------------------------
  var singles = '.section .eyebrow, .section .h2, .about-lead, .scope-body > *';
  var groups = '.about-cards > li, .stats > .stat, .classes > li, .steps > li';

  var targets = [];
  Array.prototype.forEach.call(document.querySelectorAll(singles), function (el, i) {
    el.style.setProperty('--i', String(el.matches('.scope-body > *') ? indexIn(el) : 0));
    targets.push(el);
  });
  Array.prototype.forEach.call(document.querySelectorAll(groups), function (el) {
    el.style.setProperty('--i', String(indexIn(el)));
    targets.push(el);
  });

  function indexIn(el) {
    return Array.prototype.indexOf.call(el.parentNode.children, el);
  }

  if ('IntersectionObserver' in window && targets.length) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        entry.target.classList.add('is-in');
        io.unobserve(entry.target);
        var counter = entry.target.querySelector('.stat-value[data-count]');
        if (counter) countUp(counter);
      });
    }, { threshold: 0.18, rootMargin: '0px 0px -6% 0px' });

    targets.forEach(function (el) {
      el.setAttribute('data-reveal', '');
      io.observe(el);
    });
  }

  // Angka ringkasan naik dari nol saat kartunya muncul ------------------------
  Array.prototype.forEach.call(document.querySelectorAll('.stat-value'), function (el) {
    var n = parseInt(el.textContent, 10);
    if (String(n) === el.textContent.trim()) el.setAttribute('data-count', String(n));
  });

  function countUp(el) {
    var end = parseInt(el.getAttribute('data-count'), 10);
    var began = Date.now();
    var duration = 900 + end * 60;
    el.textContent = '0';
    var timer = setInterval(function () {
      var t = Math.min(1, (Date.now() - began) / duration);
      el.textContent = String(Math.round(end * (1 - Math.pow(1 - t, 3))));
      if (t >= 1) clearInterval(timer);
    }, 30);
  }
})();
