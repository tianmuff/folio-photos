/* ═══════════════════════════════════════════════════════════
   浮光 FOLIO · 我们之间 — Application
   Zero-dependency vanilla JS. Works from file:// or any static host.
   ═══════════════════════════════════════════════════════════ */
(() => {
  'use strict';

  /* ───────────── 0. Helpers & State ───────────── */
  const $ = (sel, ctx = document) => ctx.querySelector(sel);
  const $$ = (sel, ctx = document) => Array.from(ctx.querySelectorAll(sel));
  const pad2 = n => String(n).padStart(2, '0');
  const clamp = (v, min, max) => Math.min(max, Math.max(min, v));
  const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const finePointer = window.matchMedia('(hover: hover) and (pointer: fine)').matches;

  const escapeHtml = str => String(str == null ? '' : str)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');

  const FAV_KEY = 'folio:favorites:v1';
  const loadFavorites = () => {
    try {
      const raw = JSON.parse(localStorage.getItem(FAV_KEY) || '[]');
      return new Set(Array.isArray(raw) ? raw : []);
    } catch { return new Set(); }
  };
  const saveFavorites = () => {
    try { localStorage.setItem(FAV_KEY, JSON.stringify(Array.from(state.favorites))); } catch { /* ignore */ }
  };

  const rawData = window.FOLIO_DATA || { chapters: [], photos: [] };
  const CHAPTERS = rawData.chapters || [];

  const state = {
    photos: (rawData.photos || []).map(p => ({ ...p, custom: false })),
    filter: 'all',
    favOnly: false,
    view: 'masonry',
    favorites: loadFavorites(),
    emptyAction: 'upload',
    modalOpen: false,
    menuOpen: false,
    lastModalFocus: null,
    needsGalleryRefresh: false,
    pending: [],
    uploading: false,
    activeSection: 'cover'
  };

  const chapterOf = photo => {
    if (photo && photo.custom) return { id: 'mine', no: '+', cn: '我们的胶卷', en: 'Our Roll', cap: 'OUR ROLL' };
    return CHAPTERS.find(c => c.id === photo.chapter) || { id: photo.chapter, no: '00', cn: '影集', en: 'Album', cap: 'ALBUM' };
  };
  const findPhoto = id => state.photos.find(p => p.id === id);

  /* ───────────── 1. DOM References ───────────── */
  const body = document.body;
  const preloader = $('#preloader');
  const header = $('#siteHeader');
  const scrollProgress = $('#scrollProgress');
  const mobileMenu = $('#mobileMenu');
  const menuToggle = $('#menuToggle');
  const menuClose = $('#menuClose');
  const marqueeTrack = $('#marqueeTrack');
  const galleryGrid = $('#galleryGrid');
  const galleryEmpty = $('#galleryEmpty');
  const emptyTitle = $('#emptyTitle');
  const emptyText = $('#emptyText');
  const emptyAction = $('#emptyAction');
  const favFilter = $('#favFilter');
  const favCount = $('#favCount');
  const chaptersWrap = $('#chapters');
  const interlude = $('.interlude');
  const interludeBg = $('.interlude__bg');
  const closingDrop = $('#closingDrop');

  const modal = $('#uploadModal');
  const modalPanel = $('.modal__panel', modal);
  const dropzone = $('#dropzone');
  const fileInput = $('#fileInput');
  const uploadSelected = $('#uploadSelected');
  const previewGrid = $('#previewGrid');
  const selectedCount = $('#selectedCount');
  const confirmUpload = $('#confirmUpload');
  const clearSelected = $('#clearSelected');
  const dropzoneIcon = $('.dropzone__icon', dropzone);

  const lbEl = $('#lightbox');
  const lbAmbient = $('#lightboxAmbient');
  const lbCurrent = $('#lbCurrent');
  const lbTotal = $('#lbTotal');
  const lbChapter = $('#lbChapter');
  const lbModeView = $('#lbModeView');
  const lbModePlay = $('#lbModePlay');
  const lbFav = $('#lbFav');
  const lbInfoToggle = $('#lbInfoToggle');
  const lbClose = $('#lbClose');
  const lbProgressBars = $('#lbProgressBars');
  const lbStage = $('#lbStage');
  const lbFigure = $('#lbFigure');
  const lbImage = $('#lbImage');
  const lbPrev = $('#lbPrev');
  const lbNext = $('#lbNext');
  const lbCaption = $('#lbCaption');
  const lbCapNo = $('#lbCapNo');
  const lbTitle = $('#lbTitle');
  const lbSub = $('#lbSub');
  const lbLoc = $('#lbLoc');
  const lbZoomHint = $('#lbZoomHint');
  const lbInfo = $('#lbInfo');
  const lbInfoClose = $('#lbInfoClose');
  const infoTitle = $('#infoTitle');
  const infoEn = $('#infoEn');
  const infoDesc = $('#infoDesc');
  const infoLoc = $('#infoLoc');
  const infoDate = $('#infoDate');
  const infoChapter = $('#infoChapter');
  const infoCamera = $('#infoCamera');
  const infoRatio = $('#infoRatio');
  const infoFav = $('#infoFav');
  const infoDownload = $('#infoDownload');
  const infoRemove = $('#infoRemove');
  const lbPlaybar = $('#lbPlaybar');
  const lbPlayPause = $('#lbPlayPause');
  const lbPlayLabel = $('#lbPlayLabel');
  const lbPlayDots = $('#lbPlayDots');
  const lbExitPlay = $('#lbExitPlay');
  const lbBottom = $('#lbBottom');
  const lbStrip = $('#lbStrip');
  const lbPrevBottom = $('#lbPrevBottom');
  const lbNextBottom = $('#lbNextBottom');
  const toastEl = $('#toast');
  const toastText = $('#toastText');
  const cursorDot = $('#cursorDot');
  const cursorRing = $('#cursorRing');

  /* ───────────── 2. Toast ───────────── */
  let toastTimer = 0;
  function showToast(message, duration = 2800) {
    if (!toastEl || !toastText) return;
    toastText.textContent = message;
    toastEl.classList.add('is-show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove('is-show'), duration);
  }

  /* ───────────── 3. Body Lock, Inert & Focus Trap ───────────── */
  function syncBodyLock() {
    const shouldLock = state.modalOpen || state.menuOpen || lb.open;
    body.classList.toggle('no-scroll', shouldLock);
    body.classList.toggle('lightbox-open', !!lb.open);
    if (!body.classList.contains('is-loading')) {
      body.classList.toggle('is-loaded', true);
    }
  }

  function trapFocus(e, container) {
    const focusables = $$('a[href], button:not([disabled]), input:not([disabled]), [tabindex]:not([tabindex="-1"])', container)
      .filter(el => el.offsetParent !== null && !el.closest('[inert]') && !el.hasAttribute('hidden'));
    if (!focusables.length) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (!container.contains(document.activeElement)) {
      e.preventDefault();
      (e.shiftKey ? last : first).focus();
    } else if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  }

  /* ───────────── 4. IndexedDB for Custom Photos ───────────── */
  const DB_NAME = 'folio-album-db';
  const DB_STORE = 'custom-photos';
  let dbPromise = null;

  function openDB() {
    if (!('indexedDB' in window)) return Promise.reject(new Error('IndexedDB unavailable'));
    if (dbPromise) return dbPromise;
    dbPromise = new Promise((resolve, reject) => {
      let req;
      try { req = indexedDB.open(DB_NAME, 1); } catch (err) { reject(err); return; }
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(DB_STORE)) db.createObjectStore(DB_STORE, { keyPath: 'id' });
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error || new Error('IndexedDB open failed'));
    }).catch(err => { dbPromise = null; throw err; });
    return dbPromise;
  }

  async function dbGetAll() {
    try {
      const db = await openDB();
      return await new Promise((resolve, reject) => {
        const tx = db.transaction(DB_STORE, 'readonly');
        const rq = tx.objectStore(DB_STORE).getAll();
        rq.onsuccess = () => resolve(rq.result || []);
        rq.onerror = () => reject(rq.error);
      });
    } catch { return []; }
  }

  async function dbPut(item) {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(DB_STORE, 'readwrite');
      tx.objectStore(DB_STORE).put(item);
      tx.oncomplete = () => resolve(true);
      tx.onerror = () => reject(tx.error || new Error('IndexedDB put failed'));
      tx.onabort = () => reject(tx.error || new Error('IndexedDB put aborted'));
    });
  }

  async function dbDelete(id) {
    try {
      const db = await openDB();
      return await new Promise((resolve, reject) => {
        const tx = db.transaction(DB_STORE, 'readwrite');
        tx.objectStore(DB_STORE).delete(id);
        tx.oncomplete = () => resolve(true);
        tx.onerror = () => reject(tx.error);
        tx.onabort = () => reject(tx.error);
      });
    } catch { return false; }
  }

  function normalizeCustom(row, index = 0) {
    const ratio = row.ratio || (row.width && row.height ? row.width / row.height : 1.5);
    const chapter = 'mine';
    return {
      id: row.id || `u-${Date.now()}-${index}`,
      src: row.src,
      title: row.title || `我们的瞬间 ${pad2(index + 1)}`,
      en: row.en || `Our Roll · ${pad2(index + 1)}`,
      chapter,
      location: row.location || '我们的胶卷',
      date: row.date || formatDate(new Date(row.createdAt || Date.now())),
      time: row.time || '',
      ratio,
      cardRatio: row.cardRatio || clamp(ratio, 0.68, 1.62),
      ratioLabel: row.ratioLabel || aspectLabel(row.width || 3, row.height || 2),
      camera: row.camera || '本地照片 · 已压缩存储',
      alt: row.alt || `我们的胶卷照片：${row.title || '未命名瞬间'}`,
      desc: row.desc || '由我们放入的私人记忆。愿它在这里，被好好珍藏。',
      custom: true,
      createdAt: row.createdAt || Date.now()
    };
  }

  async function loadCustomPhotos() {
    const rows = await dbGetAll();
    rows.sort((a, b) => (a.createdAt || 0) - (b.createdAt || 0));
    const normalized = rows.map((r, i) => normalizeCustom(r, i));
    if (!normalized.length) return;
    const existing = new Set(state.photos.map(p => p.id));
    let added = 0;
    normalized.forEach(p => { if (p.src && !existing.has(p.id)) { state.photos.push(p); added++; } });
    if (!added) return;
    updateCounts();
    renderGallery();
    if (lb.open) renderLightboxChrome();
  }

  /* ───────────── 5. Utility Formatting ───────────── */
  function formatDate(d) {
    const date = d instanceof Date && !isNaN(d) ? d : new Date();
    return `${date.getFullYear()}.${pad2(date.getMonth() + 1)}.${pad2(date.getDate())}`;
  }

  function gcd(a, b) {
    a = Math.abs(Math.round(a)); b = Math.abs(Math.round(b));
    while (b) { const t = b; b = a % b; a = t; }
    return a || 1;
  }

  function aspectLabel(w, h) {
    if (!w || !h) return '3 : 2';
    const ratio = w / h;
    const common = [[16, 9], [3, 2], [4, 3], [5, 4], [1, 1], [4, 5], [3, 4], [2, 3], [9, 16]];
    for (const [a, b] of common) {
      if (Math.abs(ratio - a / b) / (a / b) < 0.035) return `${a} : ${b}`;
    }
    const g = gcd(w, h);
    const a = w / g; const b = h / g;
    if (a <= 32 && b <= 32) return `${a} : ${b}`;
    return ratio >= 1 ? `${ratio.toFixed(2)} : 1` : `1 : ${(1 / ratio).toFixed(2)}`;
  }

  /* ───────────── 6. Gallery Rendering & Masonry Layout ───────────── */
  let cardObserver = null;
  let layoutRaf = 0;

  function matchesFilter(photo) {
    if (state.favOnly && !state.favorites.has(photo.id)) return false;
    if (state.filter === 'all') return true;
    return photo.chapter === state.filter;
  }
  function getFilteredPhotos() {
    return state.photos.filter(matchesFilter);
  }
  const isFav = id => state.favorites.has(id);

  function createCard(photo, index) {
    const card = document.createElement('article');
    const ch = chapterOf(photo);
    const fav = isFav(photo.id);
    card.className = `photo-card is-new${photo.custom ? ' is-custom' : ''}${fav ? ' is-fav' : ''}`;
    card.dataset.id = photo.id;
    card.style.setProperty('--ratio', photo.cardRatio || clamp(photo.ratio || 1.5, 0.68, 1.62));
    card.innerHTML = `
      <div class="photo-card__media" style="--ratio:${photo.cardRatio || clamp(photo.ratio || 1.5, 0.68, 1.62)}">
        <img src="${escapeHtml(photo.src)}" alt="${escapeHtml(photo.alt)}" loading="${index < 4 ? 'eager' : 'lazy'}" decoding="async" draggable="false">
        <span class="photo-card__badge">${photo.custom ? 'OUR ROLL' : escapeHtml(`${ch.no} / ${ch.en}`)}</span>
        <span class="photo-card__hint"><svg><use href="#i-expand"></use></svg>点击查看</span>
        <button class="photo-card__open" type="button" data-open-card="${escapeHtml(photo.id)}" aria-label="查看照片：${escapeHtml(photo.title)}"><span class="sr-only">查看照片：${escapeHtml(photo.title)}</span></button>
        <button class="photo-card__fav${fav ? ' is-fav' : ''}" type="button" data-fav="${escapeHtml(photo.id)}" aria-label="${fav ? '取消收藏' : '收藏'}《${escapeHtml(photo.title)}》" aria-pressed="${fav}">
          <svg><use href="#i-heart${fav ? '-fill' : ''}"></use></svg>
        </button>
      </div>
      <div class="photo-card__meta">
        <div class="photo-card__meta-left">
          <h3 class="photo-card__title">${escapeHtml(photo.title)}</h3>
          <p class="photo-card__loc">${escapeHtml(photo.location)}</p>
        </div>
        <div class="photo-card__meta-right">
          <span class="photo-card__en">${escapeHtml(photo.en)}</span>
          <span class="photo-card__date">${escapeHtml(photo.date)}</span>
        </div>
      </div>`;
    return card;
  }

  function updateEmptyState(count) {
    if (count > 0) { galleryEmpty.hidden = true; return; }
    galleryEmpty.hidden = false;
    const mineCount = state.photos.filter(p => p.custom).length;
    if (state.favOnly && state.favorites.size === 0) {
      state.emptyAction = 'reset';
      emptyTitle.textContent = '还没有心动的画面';
      emptyText.textContent = '遇到心动的瞬间，点一下右上角的小红心，它就会出现在这里。';
      emptyAction.innerHTML = '<span>看看全部照片</span><svg><use href="#i-arrow"></use></svg>';
    } else if (state.favOnly) {
      state.emptyAction = 'reset';
      emptyTitle.textContent = '这里还没有我们的收藏';
      emptyText.textContent = '换一个分类看看，或者取消“只看心动”，继续翻阅这本相册。';
      emptyAction.innerHTML = '<span>清除筛选条件</span><svg><use href="#i-arrow"></use></svg>';
    } else if (state.filter === 'mine' && mineCount === 0) {
      state.emptyAction = 'upload';
      emptyTitle.textContent = '这里还是一页空白';
      emptyText.textContent = '把我们的照片放进来，让故事从这里继续。';
      emptyAction.innerHTML = '<svg><use href="#i-plus"></use></svg><span>放入第一张照片</span>';
    } else {
      state.emptyAction = 'reset';
      emptyTitle.textContent = '这一页暂时空着';
      emptyText.textContent = '换一个分类看看，或者把我们的照片放进来。';
      emptyAction.innerHTML = '<span>查看全部照片</span><svg><use href="#i-arrow"></use></svg>';
    }
  }

  function renderGallery() {
    const filtered = getFilteredPhotos();
    if (cardObserver) cardObserver.disconnect();
    galleryGrid.innerHTML = '';
    galleryGrid.classList.toggle('is-contact', state.view === 'contact');
    updateEmptyState(filtered.length);

    if (!filtered.length) {
      galleryGrid.style.height = '0px';
      return;
    }

    const frag = document.createDocumentFragment();
    filtered.forEach((photo, i) => frag.appendChild(createCard(photo, i)));
    galleryGrid.appendChild(frag);

    layoutGallery();

    // Let newly inserted cards land at their computed position before enabling
    // the FLIP-style transform transition used by resize / view switches.
    requestAnimationFrame(() => requestAnimationFrame(() => {
      $$('.photo-card.is-new', galleryGrid).forEach(card => card.classList.remove('is-new'));
    }));

    if (!cardObserver && 'IntersectionObserver' in window) {
      cardObserver = new IntersectionObserver(entries => {
        entries.forEach(entry => {
          if (entry.isIntersecting) {
            entry.target.classList.add('is-visible');
            cardObserver.unobserve(entry.target);
          }
        });
      }, { rootMargin: '0px 0px -6% 0px', threshold: 0.02 });
    }

    const gridTop = galleryGrid.getBoundingClientRect().top + window.scrollY;
    const revealLine = window.scrollY + window.innerHeight * 0.94;
    $$('.photo-card', galleryGrid).forEach(card => {
      const cardTop = gridTop + card.offsetTop;
      // transform is used for positioning, so derive Y from inline transform matrix
      const m = /translate3d\([^,]+,\s*([-\d.]+)px/.exec(card.style.transform || '');
      const y = m ? parseFloat(m[1]) : cardTop - gridTop;
      const absTop = gridTop + y;
      if (absTop < revealLine) {
        card.classList.add('is-visible');
      } else if (cardObserver) {
        cardObserver.observe(card);
      } else {
        card.classList.add('is-visible');
      }
    });
  }

  function layoutGallery() {
    const cards = $$('.photo-card:not([hidden])', galleryGrid);
    if (!cards.length) { galleryGrid.style.height = '0px'; return; }
    const W = galleryGrid.clientWidth || galleryGrid.parentElement.clientWidth;
    if (!W) return;
    const contact = state.view === 'contact';
    let cols;
    if (contact) {
      cols = W >= 1100 ? 4 : W >= 760 ? 3 : W >= 520 ? 2 : 1;
    } else {
      cols = W >= 1160 ? 4 : W >= 820 ? 3 : W >= 560 ? 2 : 1;
    }
    const gapX = W >= 820 ? 28 : W >= 560 ? 20 : 16;
    const gapY = W >= 820 ? 46 : 32;
    const colW = (W - gapX * (cols - 1)) / cols;
    const heights = new Array(cols).fill(0);

    cards.forEach(card => {
      card.style.width = `${colW}px`;
      const h = card.offsetHeight;
      let col = 0;
      for (let i = 1; i < cols; i++) {
        if (heights[i] < heights[col] - 0.5) col = i;
      }
      const x = col * (colW + gapX);
      const y = heights[col];
      card.style.transform = `translate3d(${x.toFixed(2)}px, ${y.toFixed(2)}px, 0)`;
      heights[col] = y + h + gapY;
    });

    const total = Math.max(...heights) - gapY;
    galleryGrid.style.height = `${Math.max(0, total).toFixed(2)}px`;
  }

  function scheduleLayout() {
    cancelAnimationFrame(layoutRaf);
    layoutRaf = requestAnimationFrame(() => layoutGallery());
  }

  function updateCounts() {
    const counts = { all: state.photos.length, tides: 0, wild: 0, glow: 0, mine: 0 };
    state.photos.forEach(p => { if (counts[p.chapter] !== undefined) counts[p.chapter]++; });
    $$('[data-count]').forEach(el => {
      el.textContent = pad2(counts[el.dataset.count] || 0);
    });
    const totalEl = $('#totalCount');
    if (totalEl) totalEl.textContent = String(state.photos.length);
    const heroCount = $('.hero__stats div:first-child dt');
    if (heroCount) heroCount.textContent = String(state.photos.length);
    if (favCount) favCount.textContent = String(state.favorites.size);
  }

  function setFilter(filter, { scroll = false } = {}) {
    state.filter = filter;
    if (filter !== 'all' && filter !== 'mine') state.favOnly = false;
    syncFilterUI();
    renderGallery();
    if (scroll) {
      $('#gallery').scrollIntoView({ behavior: prefersReduced ? 'auto' : 'smooth', block: 'start' });
    }
  }

  function syncFilterUI() {
    $$('.filter').forEach(btn => {
      const active = btn.dataset.filter === state.filter;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', String(active));
    });
    favFilter.classList.toggle('is-active', state.favOnly);
    favFilter.setAttribute('aria-pressed', String(state.favOnly));
    const use = favFilter.querySelector('use');
    if (use) use.setAttribute('href', state.favOnly ? '#i-heart-fill' : '#i-heart');
  }

  function toggleFavorite(id) {
    if (!findPhoto(id)) return;
    const wasFav = state.favorites.has(id);
    if (wasFav) state.favorites.delete(id); else state.favorites.add(id);
    saveFavorites();
    updateFavUI();
    if (state.favOnly) {
      if (lb.open) {
        state.needsGalleryRefresh = true;
      } else {
        renderGallery();
      }
    }
    if (!wasFav) {
      // subtle heart pop on the active lightbox button
      [lbFav, infoFav].forEach(btn => {
        if (!btn) return;
        btn.animate(
          [{ transform: 'scale(1)' }, { transform: 'scale(1.22)' }, { transform: 'scale(1)' }],
          { duration: 360, easing: 'cubic-bezier(.16,1,.3,1)' }
        );
      });
    }
  }

  function updateFavUI() {
    const totalFav = state.favorites.size;
    if (favCount) favCount.textContent = String(totalFav);
    $$('.photo-card', galleryGrid).forEach(card => {
      const id = card.dataset.id;
      const fav = isFav(id);
      card.classList.toggle('is-fav', fav);
      const btn = $('[data-fav]', card);
      if (!btn) return;
      const photo = findPhoto(id);
      btn.classList.toggle('is-fav', fav);
      btn.setAttribute('aria-pressed', String(fav));
      btn.setAttribute('aria-label', `${fav ? '取消收藏' : '收藏'}《${photo ? photo.title : ''}》`);
      const use = btn.querySelector('use');
      if (use) use.setAttribute('href', fav ? '#i-heart-fill' : '#i-heart');
    });
    syncLightboxFavUI();
  }

  /* ───────────── 7. Chapters Rendering ───────────── */
  function renderChapters() {
    chaptersWrap.innerHTML = CHAPTERS.map((ch, i) => {
      const main = findPhoto(ch.mainId) || state.photos[0];
      const sub = findPhoto(ch.subId) || state.photos[1] || main;
      if (!main) return '';
      const count = state.photos.filter(p => p.chapter === ch.id).length;
      return `
      <article class="chapter${i % 2 ? ' chapter--reverse' : ''}" data-chapter="${ch.id}" data-reveal>
        <div class="chapter__visual">
          <span class="chapter__num" aria-hidden="true">${escapeHtml(ch.no)}</span>
          <figure class="chapter__main" data-open-photo="${escapeHtml(main.id)}" data-cursor="view" role="button" tabindex="0" aria-label="打开照片：${escapeHtml(main.title)}">
            <img src="${escapeHtml(main.src)}" alt="${escapeHtml(main.alt)}" loading="lazy" decoding="async" draggable="false">
          </figure>
          <figure class="chapter__sub" data-open-photo="${escapeHtml(sub.id)}" data-cursor="view" role="button" tabindex="0" aria-label="打开照片：${escapeHtml(sub.title)}">
            <img src="${escapeHtml(sub.src)}" alt="${escapeHtml(sub.alt)}" loading="lazy" decoding="async" draggable="false">
          </figure>
          <span class="chapter__tag"><i></i>CHAPTER ${escapeHtml(ch.no)} · ${escapeHtml(ch.en.toUpperCase())}</span>
        </div>
        <div class="chapter__copy">
          <div class="chapter__label"><span>${escapeHtml(ch.label)}</span><span>${escapeHtml(ch.days)}</span></div>
          <h3 class="chapter__title">${escapeHtml(ch.cn)}<span>${escapeHtml(ch.en)}</span></h3>
          <p class="chapter__lead">${escapeHtml(ch.lead)}</p>
          <p>${escapeHtml(ch.body)}</p>
          <blockquote class="chapter__quote">${ch.quote}</blockquote>
          <div class="chapter__actions">
            <button class="btn btn--outline-light" type="button" data-play-chapter="${ch.id}">
              <svg><use href="#i-play"></use></svg><span>放映本章</span><small>${count} 帧 · 约 ${Math.max(1, Math.round(count * 6.2 / 10) * 10)} 秒</small>
            </button>
            <button class="text-link" type="button" data-filter-jump="${ch.id}">查看本章照片<svg><use href="#i-arrow"></use></svg></button>
          </div>
        </div>
      </article>`;
    }).join('');
    $$('.btn--outline-light small', chaptersWrap).forEach(el => {
      el.style.fontFamily = 'var(--font-cond)';
      el.style.fontSize = '10.5px';
      el.style.letterSpacing = '.08em';
      el.style.opacity = '.6';
    });
  }

  /* ───────────── 8. Scroll Reveal Observer ───────────── */
  let revealObserver = null;
  function initRevealObserver() {
    if (!('IntersectionObserver' in window)) {
      $$('[data-reveal]').forEach(el => el.classList.add('is-revealed'));
      return;
    }
    if (!revealObserver) {
      revealObserver = new IntersectionObserver(entries => {
        entries.forEach(entry => {
          if (entry.isIntersecting) {
            entry.target.classList.add('is-revealed');
            revealObserver.unobserve(entry.target);
          }
        });
      }, { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
    }
    $$('[data-reveal]:not(.is-revealed)').forEach(el => revealObserver.observe(el));
  }

  /* ───────────── 9. Preloader & Hero Choreography ───────────── */
  function runPreloader() {
    if (prefersReduced) {
      body.classList.remove('is-loading');
      body.classList.add('is-loaded');
      if (preloader) preloader.setAttribute('aria-hidden', 'true');
      return;
    }
    const num = $('#preloaderNum');
    const bar = $('#preloaderBar');
    const duration = 1200;
    const start = performance.now();
    let finished = false;

    const paint = () => {
      const t = clamp((performance.now() - start) / duration, 0, 1);
      const eased = 1 - Math.pow(1 - t, 3);
      if (num && !finished) num.textContent = pad2(Math.round(eased * 100));
      if (bar) bar.style.transform = `scaleX(${eased})`;
      if (t < 1 && !finished) requestAnimationFrame(paint);
    };
    requestAnimationFrame(paint);

    const finish = () => {
      if (finished) return;
      finished = true;
      const wait = Math.max(0, duration - (performance.now() - start));
      setTimeout(() => {
        if (num) num.textContent = '100';
        if (bar) bar.style.transform = 'scaleX(1)';
        body.classList.remove('is-loading');
        body.classList.add('is-loaded');
        setTimeout(() => { if (preloader) preloader.setAttribute('aria-hidden', 'true'); }, 1150);
      }, wait);
    };

    if (document.readyState === 'complete') finish();
    else window.addEventListener('load', finish, { once: true });
    setTimeout(finish, 2800);
  }

  /* ───────────── 10. Header Scroll, Parallax & Active Nav ───────────── */
  const sectionIds = ['cover', 'gallery', 'journey', 'closing'];
  const navLinks = $$('.nav__link');
  let scrollTicking = false;

  function updateScrollEffects() {
    scrollTicking = false;
    const y = window.scrollY || document.documentElement.scrollTop || 0;
    header.classList.toggle('is-scrolled', y > 24);
    const max = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    const progress = clamp(y / max, 0, 1);
    if (scrollProgress) scrollProgress.style.transform = `scaleX(${progress.toFixed(4)})`;

    // active nav section
    let active = 'cover';
    const probe = window.innerHeight * 0.38;
    for (const id of sectionIds) {
      const sec = document.getElementById(id);
      if (sec && sec.getBoundingClientRect().top <= probe) active = id;
    }
    if (y + window.innerHeight >= document.documentElement.scrollHeight - 4) active = 'closing';
    if (active !== state.activeSection) {
      state.activeSection = active;
      navLinks.forEach(link => link.classList.toggle('is-active', link.dataset.nav === active));
    }

    if (prefersReduced) return;

    // interlude background parallax
    if (interlude && interludeBg) {
      const r = interlude.getBoundingClientRect();
      if (r.bottom > -100 && r.top < window.innerHeight + 100) {
        const p = (r.top + r.height / 2 - window.innerHeight / 2) / window.innerHeight;
        interludeBg.style.transform = `translate3d(0, ${(p * 74).toFixed(2)}px, 0)`;
      }
    }
    // chapter main image gentle parallax against the smaller overlapping photo
    $$('.chapter__main').forEach(fig => {
      const r = fig.getBoundingClientRect();
      if (r.bottom < -80 || r.top > window.innerHeight + 80) return;
      const p = (r.top + r.height / 2 - window.innerHeight / 2) / window.innerHeight;
      fig.style.transform = `translate3d(0, ${(p * -34).toFixed(2)}px, 0)`;
    });
  }

  function onScroll() {
    if (!scrollTicking) {
      scrollTicking = true;
      requestAnimationFrame(updateScrollEffects);
    }
  }

  function initHeroParallax() {
    if (!finePointer || prefersReduced) return;
    const hero = $('#cover');
    if (!hero) return;
    const cards = $$('.hero-card', hero);
    hero.addEventListener('pointermove', e => {
      const r = hero.getBoundingClientRect();
      const nx = (e.clientX - r.left) / r.width - 0.5;
      const ny = (e.clientY - r.top) / r.height - 0.5;
      cards.forEach(card => {
        const depth = parseFloat(card.dataset.parallax || '0.03');
        card.style.setProperty('--tx', `${(nx * depth * 1000).toFixed(2)}px`);
        card.style.setProperty('--ty', `${(ny * depth * 1000).toFixed(2)}px`);
      });
    });
    hero.addEventListener('pointerleave', () => {
      cards.forEach(card => {
        card.style.setProperty('--tx', '0px');
        card.style.setProperty('--ty', '0px');
      });
    });
  }

  /* ───────────── 11. Custom Cursor ───────────── */
  function initCursor() {
    if (!finePointer || prefersReduced || !cursorDot || !cursorRing) return;
    const html = document.documentElement;
    html.classList.add('has-cursor');
    let mx = window.innerWidth / 2, my = window.innerHeight / 2;
    let rx = mx, ry = my;
    let rafId = 0;
    let visible = false;

    const render = () => {
      rx += (mx - rx) * 0.2;
      ry += (my - ry) * 0.2;
      cursorDot.style.transform = `translate3d(${mx}px, ${my}px, 0)`;
      cursorRing.style.transform = `translate3d(${rx}px, ${ry}px, 0)`;
      rafId = requestAnimationFrame(render);
    };

    const viewSelector = '.hero-card, .photo-card__media, .chapter__main, .chapter__sub, .arch-frame, [data-cursor="view"]';
    window.addEventListener('pointermove', e => {
      if (e.pointerType !== 'mouse') return;
      mx = e.clientX; my = e.clientY;
      if (!visible) { visible = true; rx = mx; ry = my; }
      if (!rafId) rafId = requestAnimationFrame(render);
      const target = e.target instanceof Element ? e.target : null;
      const isView = !!(target && target.closest(viewSelector) && !target.closest('.photo-card__fav'));
      html.classList.toggle('cursor-active', isView);
    }, { passive: true });

    document.addEventListener('pointerleave', () => {
      visible = false;
      cancelAnimationFrame(rafId);
      rafId = 0;
      cursorDot.style.opacity = '0';
      cursorRing.style.opacity = '0';
    });
    document.addEventListener('pointerenter', () => {
      cursorDot.style.opacity = '';
      cursorRing.style.opacity = '';
    });
  }

  /* ───────────── 12. Ambient Sound (Web Audio synthesis) ───────────── */
  const Ambient = (() => {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    let ctx = null;
    let master = null;
    let built = false;
    let playing = false;
    const nodes = [];

    function build() {
      if (built || !AudioCtx) return;
      ctx = new AudioCtx();
      master = ctx.createGain();
      master.gain.value = 0;
      master.connect(ctx.destination);

      // Warm, slowly breathing pad
      const padFilter = ctx.createBiquadFilter();
      padFilter.type = 'lowpass';
      padFilter.frequency.value = 540;
      padFilter.Q.value = 0.5;
      const padLevel = ctx.createGain();
      padLevel.gain.value = 0.52;
      padFilter.connect(padLevel);
      padLevel.connect(master);

      const chord = [
        [73.42, 0.15, 'sine', -4], [110.0, 0.11, 'sine', 3], [146.83, 0.10, 'triangle', -2],
        [185.0, 0.075, 'triangle', 4], [220.0, 0.06, 'sine', -3], [277.18, 0.045, 'sine', 2]
      ];
      chord.forEach(([freq, gain, type, detune], i) => {
        const osc = ctx.createOscillator();
        osc.type = type;
        osc.frequency.value = freq;
        osc.detune.value = detune;
        const g = ctx.createGain();
        g.gain.value = gain;
        osc.connect(g);
        g.connect(padFilter);
        osc.start();
        nodes.push(osc);

        const lfo = ctx.createOscillator();
        lfo.frequency.value = 0.045 + i * 0.011;
        const lfoGain = ctx.createGain();
        lfoGain.gain.value = gain * 0.38;
        lfo.connect(lfoGain);
        lfoGain.connect(g.gain);
        lfo.start();
        nodes.push(lfo);
      });

      // Filter drift
      const filterLfo = ctx.createOscillator();
      filterLfo.frequency.value = 0.035;
      const filterDepth = ctx.createGain();
      filterDepth.gain.value = 190;
      filterLfo.connect(filterDepth);
      filterDepth.connect(padFilter.frequency);
      filterLfo.start();
      nodes.push(filterLfo);

      // Soft ocean wash (brown-ish noise)
      const bufferLen = ctx.sampleRate * 4;
      const buffer = ctx.createBuffer(1, bufferLen, ctx.sampleRate);
      const data = buffer.getChannelData(0);
      let last = 0;
      for (let i = 0; i < bufferLen; i++) {
        const white = Math.random() * 2 - 1;
        last = (last + 0.02 * white) / 1.02;
        data[i] = last * 3.4;
      }
      const noise = ctx.createBufferSource();
      noise.buffer = buffer;
      noise.loop = true;
      const noiseFilter = ctx.createBiquadFilter();
      noiseFilter.type = 'lowpass';
      noiseFilter.frequency.value = 640;
      noiseFilter.Q.value = 0.4;
      const noiseGain = ctx.createGain();
      noiseGain.gain.value = 0.085;
      noise.connect(noiseFilter);
      noiseFilter.connect(noiseGain);
      noiseGain.connect(master);
      noise.start();
      nodes.push(noise);

      const waveLfo = ctx.createOscillator();
      waveLfo.frequency.value = 0.082;
      const waveDepth = ctx.createGain();
      waveDepth.gain.value = 0.052;
      waveLfo.connect(waveDepth);
      waveDepth.connect(noiseGain.gain);
      waveLfo.start();
      nodes.push(waveLfo);

      built = true;
    }

    function updateUI() {
      $$('#soundToggle, [data-sound-toggle]').forEach(btn => {
        btn.classList.toggle('is-on', playing);
        btn.setAttribute('aria-pressed', String(playing));
        btn.title = playing ? '关闭环境声' : '开启环境声';
      });
    }

    async function toggle() {
      if (!AudioCtx) { showToast('当前浏览器不支持环境声'); return; }
      try {
        build();
        if (ctx.state === 'suspended') await ctx.resume();
      } catch (err) {
        showToast('环境声开启失败，请再试一次');
        return;
      }
      playing = !playing;
      const now = ctx.currentTime;
      master.gain.cancelScheduledValues(now);
      master.gain.setValueAtTime(master.gain.value, now);
      master.gain.linearRampToValueAtTime(playing ? 0.42 : 0, now + (playing ? 2.4 : 1.1));
      updateUI();
      showToast(playing ? '环境声已开启 · 潮汐与慢拍合成音' : '环境声已关闭');
    }

    function shutter() {
      if (!playing || !ctx || ctx.state !== 'running') return;
      try {
        const now = ctx.currentTime;
        const len = Math.floor(ctx.sampleRate * 0.09);
        const buf = ctx.createBuffer(1, len, ctx.sampleRate);
        const d = buf.getChannelData(0);
        for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, 3);
        const src = ctx.createBufferSource();
        src.buffer = buf;
        const bp = ctx.createBiquadFilter();
        bp.type = 'bandpass';
        bp.frequency.value = 1900;
        bp.Q.value = 0.9;
        const g = ctx.createGain();
        g.gain.setValueAtTime(0.0001, now);
        g.gain.exponentialRampToValueAtTime(0.16, now + 0.006);
        g.gain.exponentialRampToValueAtTime(0.0001, now + 0.085);
        src.connect(bp); bp.connect(g); g.connect(master);
        src.start(now);
        src.stop(now + 0.1);
      } catch { /* silent */ }
    }

    return { toggle, shutter, get playing() { return playing; } };
  })();

  /* ───────────── 13. Mobile Menu ───────────── */
  function openMenu() {
    if (state.menuOpen) return;
    state.menuOpen = true;
    mobileMenu.classList.add('is-open');
    mobileMenu.setAttribute('aria-hidden', 'false');
    mobileMenu.inert = false;
    menuToggle.setAttribute('aria-expanded', 'true');
    syncBodyLock();
    setTimeout(() => menuClose.focus({ preventScroll: true }), 120);
  }
  function closeMenu({ restoreFocus = true } = {}) {
    if (!state.menuOpen) return;
    state.menuOpen = false;
    mobileMenu.classList.remove('is-open');
    mobileMenu.setAttribute('aria-hidden', 'true');
    mobileMenu.inert = true;
    menuToggle.setAttribute('aria-expanded', 'false');
    syncBodyLock();
    if (restoreFocus) menuToggle.focus({ preventScroll: true });
  }

  /* ───────────── 14. Lightbox ───────────── */
  const lb = {
    open: false,
    list: [],
    index: 0,
    playing: false,
    paused: false,
    info: false,
    zoomed: false,
    dragMoved: false,
    lastFocus: null,
    loadToken: 0,
    swapTimer: 0,
    raf: 0,
    idleTimer: 0,
    bars: [],
    dots: [],
    thumbs: [],
    progress: 0,
    dur: 6400
  };
  const timer = { id: 0, startAt: 0, elapsed: 0, dur: lb.dur };

  function lbCurrentPhoto() {
    return lb.list[lb.index] || null;
  }

  function enterPlayMode() {
    if (!lb.open) return;
    if (lb.info) setInfo(false);
    lb.playing = true;
    lb.paused = false;
    lbEl.classList.add('is-playing');
    lbEl.classList.remove('is-paused', 'is-idle');
    lbModePlay.classList.add('is-active');
    lbModePlay.setAttribute('aria-pressed', 'true');
    lbModeView.classList.remove('is-active');
    lbModeView.setAttribute('aria-pressed', 'false');
    updatePlayButtons('playing');
    restartSlideTimer();
    markActivity();
  }

  function exitPlayMode() {
    lb.playing = false;
    lb.paused = false;
    lbEl.classList.remove('is-playing', 'is-paused', 'is-idle');
    clearSlideTimers();
    lbImage.style.animation = 'none';
    lbModeView.classList.add('is-active');
    lbModeView.setAttribute('aria-pressed', 'true');
    lbModePlay.classList.remove('is-active');
    lbModePlay.setAttribute('aria-pressed', 'false');
    updatePlayButtons('stopped');
    lb.bars.forEach(b => b.style.setProperty('--p', '0'));
    scrollActiveThumb();
  }

  function updatePlayButtons(mode) {
    const use = lbPlayPause.querySelector('use');
    if (use) use.setAttribute('href', mode === 'playing' ? '#i-pause' : '#i-play');
    lbPlayPause.setAttribute('aria-label', mode === 'playing' ? '暂停放映' : '继续放映');
    lbPlayLabel.textContent = mode === 'playing' ? '自动放映中' : (mode === 'paused' ? '已暂停 · 点击继续' : '自动放映');
  }

  function clearSlideTimers() {
    if (timer.id) { clearTimeout(timer.id); timer.id = 0; }
    cancelAnimationFrame(lb.raf);
    lb.raf = 0;
    clearTimeout(lb.idleTimer);
    lb.idleTimer = 0;
  }

  function restartSlideTimer() {
    clearSlideTimers();
    timer.elapsed = 0;
    timer.dur = lb.dur;
    updateProgress(lb.index, 0);
    if (!lb.playing || lb.paused) return;
    runSlideTimer(0);
  }

  function runSlideTimer(elapsed) {
    if (!lb.playing || lb.paused) return;
    if (timer.id) clearTimeout(timer.id);
    cancelAnimationFrame(lb.raf);
    timer.elapsed = elapsed;
    timer.startAt = performance.now() - elapsed;
    const remaining = Math.max(60, timer.dur - elapsed);
    timer.id = setTimeout(() => {
      if (lb.playing && !lb.paused) {
        showLightboxPhoto(lb.index + 1, { direction: 1 });
      }
    }, remaining);

    const tick = now => {
      if (!lb.playing || lb.paused) return;
      const cur = Math.min(timer.dur, now - timer.startAt);
      timer.elapsed = cur;
      updateProgress(lb.index, cur / timer.dur);
      lb.raf = requestAnimationFrame(tick);
    };
    lb.raf = requestAnimationFrame(tick);
  }

  function pauseSlideTimer() {
    if (timer.id) { clearTimeout(timer.id); timer.id = 0; }
    cancelAnimationFrame(lb.raf);
    lb.raf = 0;
    timer.elapsed = clamp(performance.now() - timer.startAt, 0, timer.dur);
    updateProgress(lb.index, timer.elapsed / timer.dur);
  }

  function resumeSlideTimer() {
    if (!lb.playing || lb.paused) return;
    runSlideTimer(clamp(timer.elapsed, 0, timer.dur));
  }

  function updateProgress(index, p) {
    const bar = lb.bars[index];
    if (bar) bar.style.setProperty('--p', clamp(p, 0, 1).toFixed(4));
  }

  function pausePlayback() {
    if (!lb.playing || lb.paused) return;
    lb.paused = true;
    lbEl.classList.add('is-paused');
    lbEl.classList.remove('is-idle');
    clearTimeout(lb.idleTimer);
    pauseSlideTimer();
    updatePlayButtons('paused');
  }

  function resumePlayback() {
    if (!lb.playing || !lb.paused) return;
    lb.paused = false;
    lbEl.classList.remove('is-paused', 'is-idle');
    updatePlayButtons('playing');
    resumeSlideTimer();
    markActivity();
  }

  function togglePlayPause() {
    if (!lb.open) return;
    if (!lb.playing) {
      enterPlayMode();
      showToast('自动放映已开始 · 每 6 秒切换一帧', 2200);
    } else if (lb.paused) {
      resumePlayback();
    } else {
      pausePlayback();
    }
    markActivity();
  }

  function markActivity() {
    if (!lb.playing) return;
    lbEl.classList.remove('is-idle');
    clearTimeout(lb.idleTimer);
    if (lb.paused) return;
    lb.idleTimer = setTimeout(() => {
      if (lb.playing && !lb.paused) lbEl.classList.add('is-idle');
    }, 2800);
  }

  function buildLightboxChrome() {
    const n = lb.list.length;
    lbProgressBars.innerHTML = lb.list.map(() => '<i></i>').join('');
    lb.bars = $$('i', lbProgressBars);
    lbPlayDots.innerHTML = lb.list.map(() => '<i></i>').join('');
    lb.dots = $$('i', lbPlayDots);
    lbStrip.innerHTML = lb.list.map((p, i) => `
      <button class="lightbox__thumb" type="button" data-lb-thumb="${i}" role="listitem" aria-label="查看第 ${i + 1} 张：${escapeHtml(p.title)}">
        <img src="${escapeHtml(p.src)}" alt="" loading="lazy" draggable="false">
      </button>`).join('');
    lb.thumbs = $$('.lightbox__thumb', lbStrip);
    lbEl.classList.toggle('is-single', n <= 1);
    lbTotal.textContent = pad2(n);
  }

  function renderLightboxChrome() {
    buildLightboxChrome();
    if (lb.open) updateLightboxChrome(lb.index);
  }

  function updateLightboxChrome(index) {
    lb.bars.forEach((b, i) => {
      b.classList.toggle('is-done', i < index);
      b.style.setProperty('--p', i < index ? '1' : '0');
    });
    lb.dots.forEach((d, i) => {
      d.classList.toggle('is-done', i < index);
      d.classList.toggle('is-active', i === index);
    });
    lb.thumbs.forEach((t, i) => {
      const active = i === index;
      t.classList.toggle('is-active', active);
      if (active) t.setAttribute('aria-current', 'true'); else t.removeAttribute('aria-current');
    });
    scrollActiveThumb();
  }

  function scrollActiveThumb() {
    const active = lb.thumbs[lb.index];
    if (!active) return;
    const aRect = active.getBoundingClientRect();
    const sRect = lbStrip.getBoundingClientRect();
    if (aRect.left < sRect.left + 12 || aRect.right > sRect.right - 12) {
      const delta = (aRect.left + aRect.width / 2) - (sRect.left + sRect.width / 2);
      lbStrip.scrollBy({ left: delta, behavior: prefersReduced ? 'auto' : 'smooth' });
    }
  }

  function syncLightboxFavUI() {
    const photo = lbCurrentPhoto();
    if (!photo) return;
    const fav = isFav(photo.id);
    lbFav.classList.toggle('is-fav', fav);
    lbFav.setAttribute('aria-pressed', String(fav));
    lbFav.setAttribute('aria-label', fav ? '取消收藏这张照片' : '收藏这张照片');
    const lbUse = lbFav.querySelector('use');
    if (lbUse) lbUse.setAttribute('href', fav ? '#i-heart-fill' : '#i-heart');
    infoFav.classList.toggle('is-fav', fav);
    const infoUse = infoFav.querySelector('use');
    if (infoUse) infoUse.setAttribute('href', fav ? '#i-heart-fill' : '#i-heart');
    const infoSpan = infoFav.querySelector('span');
    if (infoSpan) infoSpan.textContent = fav ? '已收藏' : '收藏这张';
  }

  function positionLightboxMeta(photo) {
    const ch = chapterOf(photo);
    lbCurrent.textContent = pad2(lb.index + 1);
    lbTotal.textContent = pad2(lb.list.length);
    lbChapter.textContent = photo.custom ? '我们的胶卷 · OUR ROLL' : `${ch.cn} · ${ch.en.toUpperCase()}`;

    lbCapNo.textContent = pad2(lb.index + 1);
    lbTitle.textContent = photo.title;
    lbSub.textContent = photo.en || '';
    lbLoc.textContent = [photo.location, photo.date, photo.time].filter(Boolean).join(' · ');

    infoTitle.textContent = photo.title;
    infoEn.textContent = photo.en || '';
    infoDesc.textContent = photo.desc || '';
    infoLoc.textContent = photo.location || '—';
    infoDate.textContent = [photo.date, photo.time].filter(Boolean).join(' · ') || '—';
    infoChapter.textContent = photo.custom ? '我们的胶卷 / Our Roll' : `${ch.no} · ${ch.cn} / ${ch.en}`;
    infoCamera.textContent = photo.camera || '—';
    infoRatio.textContent = photo.ratioLabel || '—';
    infoRemove.hidden = !photo.custom;
    infoDownload.href = photo.src;
    infoDownload.download = `浮光-${photo.title}.${photo.custom ? 'jpg' : 'webp'}`;
    syncLightboxFavUI();
  }

  function showLightboxPhoto(index, { direction = 0, initial = false, keepTimer = false } = {}) {
    const n = lb.list.length;
    if (!n) return;
    lb.index = ((index % n) + n) % n;
    const photo = lbCurrentPhoto();
    if (!photo) return;

    // Reset zoom & pan
    lb.zoomed = false;
    lb.dragMoved = false;
    lbFigure.classList.remove('is-zoomed', 'is-dragging');
    lbEl.classList.remove('is-zoomed-view');
    lbFigure.style.removeProperty('--zoom');
    lbFigure.style.setProperty('--pan-x', '0px');
    lbFigure.style.setProperty('--pan-y', '0px');

    positionLightboxMeta(photo);
    updateLightboxChrome(lb.index);

    if (photo.src) {
      lbAmbient.style.backgroundImage = `url("${photo.src.replace(/"/g, '%22')}")`;
    }

    // Reset per-slide timer progress
    timer.elapsed = 0;
    updateProgress(lb.index, 0);
    if (lb.playing && !lb.paused) restartSlideTimer();
    else clearSlideTimers();

    // Swap image with a soft directional fade
    const token = ++lb.loadToken;
    clearTimeout(lb.swapTimer);
    lbFigure.style.setProperty('--dir-x', direction < 0 ? '-26px' : (direction > 0 ? '26px' : '0px'));
    lbFigure.classList.add('is-switching');
    if (!initial) lbFigure.classList.add('is-loading');
    else lbFigure.classList.remove('is-loading');

    const reveal = () => {
      if (token !== lb.loadToken) return;
      lbFigure.classList.remove('is-switching', 'is-loading');
      if (lb.playing) {
        lbImage.style.animation = 'none';
        void lbImage.offsetWidth;
        lbImage.style.animation = '';
        const cur = lbCurrentPhoto();
        if (cur) lbAmbient.style.backgroundImage = `url("${cur.src.replace(/"/g, '%22')}")`;
      }
    };

    const swap = () => {
      if (token !== lb.loadToken) return;
      if (lbImage.getAttribute('src') === photo.src && lbImage.complete && lbImage.naturalWidth) {
        reveal();
        return;
      }
      lbImage.onload = () => {
        if (token !== lb.loadToken) return;
        lbImage.onload = null; lbImage.onerror = null;
        if (initial) reveal(); else requestAnimationFrame(reveal);
      };
      lbImage.onerror = () => {
        if (token !== lb.loadToken) return;
        lbImage.onload = null; lbImage.onerror = null;
        reveal();
      };
      lbImage.src = photo.src;
      lbImage.alt = photo.alt || photo.title;
      if (lbImage.complete && lbImage.naturalWidth) {
        lbImage.onload = null; lbImage.onerror = null;
        if (initial) reveal(); else requestAnimationFrame(reveal);
      }
    };

    if (initial) {
      // small delay lets the overlay's opening transition show the first frame gracefully
      lb.swapTimer = setTimeout(swap, 60);
    } else {
      lb.swapTimer = setTimeout(swap, 150);
    }

    // Warm the adjacent frames
    const prevP = lb.list[(lb.index - 1 + n) % n];
    const nextP = lb.list[(lb.index + 1) % n];
    [prevP, nextP].forEach(p => { if (p && p !== photo) { const im = new Image(); im.src = p.src; } });
  }

  function openLightbox(list, index = 0, { playing = false } = {}) {
    const safeList = (list || []).filter(Boolean);
    if (!safeList.length) return;
    if (!lb.open) lb.lastFocus = document.activeElement;
    lb.list = safeList.slice();
    lb.index = clamp(index, 0, lb.list.length - 1);
    lb.open = true;
    lb.playing = false;
    lb.paused = false;
    lb.info = false;
    lb.zoomed = false;
    lb.loadToken++;
    clearTimeout(lb.swapTimer);
    clearSlideTimers();

    // reset chrome / overlays
    lbEl.classList.remove('is-playing', 'is-paused', 'is-idle', 'has-info', 'is-zoomed-view');
    lbInfo.classList.remove('is-open');
    lbInfo.setAttribute('aria-hidden', 'true');
    lbInfo.inert = true;
    lbInfoToggle.classList.remove('is-active');
    lbInfoToggle.setAttribute('aria-pressed', 'false');
    lbZoomHint.classList.remove('is-hidden');
    lbFigure.classList.remove('is-zoomed', 'is-dragging');
    lbFigure.style.removeProperty('--zoom');
    lbFigure.style.setProperty('--pan-x', '0px');
    lbFigure.style.setProperty('--pan-y', '0px');

    lbEl.classList.add('is-open');
    lbEl.setAttribute('aria-hidden', 'false');
    lbEl.inert = false;
    syncBodyLock();

    buildLightboxChrome();
    showLightboxPhoto(lb.index, { initial: true });

    if (playing) enterPlayMode();
    else exitPlayMode();

    Ambient.shutter();
    setTimeout(() => {
      if (lb.open) lbClose.focus({ preventScroll: true });
    }, 180);
  }

  function closeLightbox() {
    if (!lb.open) return;
    lb.open = false;
    lb.loadToken++;
    clearTimeout(lb.swapTimer);
    exitPlayMode();
    lbEl.classList.remove('is-open', 'has-info', 'is-zoomed-view', 'is-single');
    lbEl.setAttribute('aria-hidden', 'true');
    lbEl.inert = true;
    lbInfo.setAttribute('aria-hidden', 'true');
    lbInfo.inert = true;
    lb.info = false;
    lbInfoToggle.classList.remove('is-active');
    lbInfoToggle.setAttribute('aria-pressed', 'false');
    lbFigure.classList.remove('is-zoomed', 'is-dragging', 'is-switching', 'is-loading');
    lbFigure.style.removeProperty('--zoom');
    lbFigure.style.setProperty('--pan-x', '0px');
    lbFigure.style.setProperty('--pan-y', '0px');
    lbImage.style.animation = '';
    syncBodyLock();
    if (state.needsGalleryRefresh) {
      state.needsGalleryRefresh = false;
      renderGallery();
    }
    const focusTarget = lb.lastFocus;
    lb.lastFocus = null;
    if (focusTarget && document.contains(focusTarget) && typeof focusTarget.focus === 'function') {
      focusTarget.focus({ preventScroll: true });
    }
  }

  function openLightboxByCard(id) {
    const filtered = getFilteredPhotos();
    let list = filtered;
    let idx = filtered.findIndex(p => p.id === id);
    if (idx < 0) { list = state.photos; idx = list.findIndex(p => p.id === id); }
    if (idx < 0) return;
    openLightbox(list, idx, { playing: false });
  }

  function openLightboxByRef(id) {
    const list = state.photos;
    const idx = list.findIndex(p => p.id === id);
    if (idx < 0) return;
    openLightbox(list, idx, { playing: false });
  }

  function startSlideshow(scope = 'all') {
    let list;
    let start = 0;
    if (scope === 'all') {
      list = getFilteredPhotos();
      if (!list.length) list = state.photos.slice();
    } else {
      list = state.photos.filter(p => p.chapter === scope);
      if (!list.length) list = state.photos.slice();
    }
    openLightbox(list, start, { playing: true });
  }

  function setInfo(open) {
    if (!lb.open) return;
    if (open && lb.playing) exitPlayMode();
    lb.info = open;
    lbEl.classList.toggle('has-info', open);
    lbInfo.setAttribute('aria-hidden', String(!open));
    lbInfo.inert = !open;
    lbInfoToggle.classList.toggle('is-active', open);
    lbInfoToggle.setAttribute('aria-pressed', String(open));
    lbInfoToggle.setAttribute('aria-label', open ? '隐藏照片信息' : '显示照片信息');
  }

  function toggleZoom(force) {
    if (!lb.open || lb.playing) return;
    const next = typeof force === 'boolean' ? force : !lb.zoomed;
    lb.zoomed = next;
    lbEl.classList.toggle('is-zoomed-view', next);
    lbFigure.classList.toggle('is-zoomed', next);
    lbFigure.style.setProperty('--zoom', next ? '1.85' : '1');
    if (!next) {
      lbFigure.classList.remove('is-dragging');
      lbFigure.style.setProperty('--pan-x', '0px');
      lbFigure.style.setProperty('--pan-y', '0px');
    }
  }

  function initLightboxInteractions() {
    lbClose.addEventListener('click', closeLightbox);
    lbPrev.addEventListener('click', () => { showLightboxPhoto(lb.index - 1, { direction: -1 }); markActivity(); });
    lbNext.addEventListener('click', () => { showLightboxPhoto(lb.index + 1, { direction: 1 }); markActivity(); });
    lbPrevBottom.addEventListener('click', () => { showLightboxPhoto(lb.index - 1, { direction: -1 }); markActivity(); });
    lbNextBottom.addEventListener('click', () => { showLightboxPhoto(lb.index + 1, { direction: 1 }); markActivity(); });
    lbModeView.addEventListener('click', () => {
      if (lb.playing) exitPlayMode();
      markActivity();
    });
    lbModePlay.addEventListener('click', () => {
      if (!lb.playing) enterPlayMode();
      else if (lb.paused) resumePlayback();
      markActivity();
    });
    lbFav.addEventListener('click', () => { const p = lbCurrentPhoto(); if (p) toggleFavorite(p.id); });
    infoFav.addEventListener('click', () => { const p = lbCurrentPhoto(); if (p) toggleFavorite(p.id); });
    lbInfoToggle.addEventListener('click', () => setInfo(!lb.info));
    lbInfoClose.addEventListener('click', () => setInfo(false));
    lbPlayPause.addEventListener('click', () => { togglePlayPause(); });
    lbExitPlay.addEventListener('click', () => { exitPlayMode(); showToast('已退出自动放映', 1600); });
    infoRemove.addEventListener('click', () => {
      const p = lbCurrentPhoto();
      if (p && p.custom) removeCustomPhoto(p.id);
    });

    lbStrip.addEventListener('click', e => {
      const thumb = e.target.closest('[data-lb-thumb]');
      if (!thumb) return;
      const idx = parseInt(thumb.dataset.lbThumb, 10);
      if (isNaN(idx) || idx === lb.index) return;
      showLightboxPhoto(idx, { direction: idx > lb.index ? 1 : -1 });
      markActivity();
    });

    // Image click → zoom toggle (suppressed after dragging / swiping)
    lbImage.addEventListener('click', e => {
      e.stopPropagation();
      if (lb.swipeMoved) { lb.swipeMoved = false; return; }
      if (lb.dragMoved) { lb.dragMoved = false; return; }
      if (lb.playing) return;
      toggleZoom();
    });

    // Drag-to-pan while zoomed
    let drag = null;
    lbImage.addEventListener('pointerdown', e => {
      if (!lb.zoomed || lb.playing) return;
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      e.preventDefault();
      drag = {
        id: e.pointerId, sx: e.clientX, sy: e.clientY,
        px: parseFloat(lbFigure.style.getPropertyValue('--pan-x')) || 0,
        py: parseFloat(lbFigure.style.getPropertyValue('--pan-y')) || 0,
        moved: false
      };
      lb.dragMoved = false;
      lbFigure.classList.add('is-dragging');
      try { lbImage.setPointerCapture(e.pointerId); } catch { /* ignore */ }
    });
    lbImage.addEventListener('pointermove', e => {
      if (!drag || e.pointerId !== drag.id) return;
      const dx = e.clientX - drag.sx;
      const dy = e.clientY - drag.sy;
      if (Math.abs(dx) > 4 || Math.abs(dy) > 4) drag.moved = true;
      const zoomScale = 1.85;
      const maxX = Math.max(40, lbImage.offsetWidth * (zoomScale - 1) * 0.5);
      const maxY = Math.max(40, lbImage.offsetHeight * (zoomScale - 1) * 0.5);
      const nx = clamp(drag.px + dx, -maxX, maxX);
      const ny = clamp(drag.py + dy, -maxY, maxY);
      lbFigure.style.setProperty('--pan-x', `${nx.toFixed(1)}px`);
      lbFigure.style.setProperty('--pan-y', `${ny.toFixed(1)}px`);
    });
    const endDrag = e => {
      if (!drag || e.pointerId !== drag.id) return;
      if (drag.moved) lb.dragMoved = true;
      try { lbImage.releasePointerCapture(drag.id); } catch { /* ignore */ }
      lbFigure.classList.remove('is-dragging');
      drag = null;
      setTimeout(() => { lb.dragMoved = false; }, 60);
    };
    lbImage.addEventListener('pointerup', endDrag);
    lbImage.addEventListener('pointercancel', endDrag);

    // Touch / pointer swipe on stage for prev / next
    let swipe = null;
    lb.swipeMoved = false;
    lbStage.addEventListener('pointerdown', e => {
      if (e.target.closest('button')) return;
      if (lb.zoomed) return;
      if (e.pointerType === 'touch' || e.pointerType === 'pen') {
        swipe = { id: e.pointerId, x: e.clientX, y: e.clientY, moved: false };
        lb.swipeMoved = false;
      }
    });
    lbStage.addEventListener('pointermove', e => {
      if (!swipe || e.pointerId !== swipe.id) return;
      const dx = e.clientX - swipe.x, dy = e.clientY - swipe.y;
      if (Math.abs(dx) > 8 && Math.abs(dx) > Math.abs(dy)) swipe.moved = true;
    });
    const endSwipe = e => {
      if (!swipe || e.pointerId !== swipe.id) return;
      const dx = e.clientX - swipe.x, dy = e.clientY - swipe.y;
      if (swipe.moved && Math.abs(dx) > 54 && Math.abs(dx) > Math.abs(dy) * 1.25) {
        lb.swipeMoved = true;
        showLightboxPhoto(lb.index + (dx < 0 ? 1 : -1), { direction: dx < 0 ? 1 : -1 });
        markActivity();
        setTimeout(() => { lb.swipeMoved = false; }, 80);
      }
      swipe = null;
    };
    lbStage.addEventListener('pointerup', endSwipe);
    lbStage.addEventListener('pointercancel', () => { swipe = null; });

    // Activity wake-up for immersive play mode
    ['pointermove', 'pointerdown', 'keydown', 'touchstart'].forEach(evt => {
      lbEl.addEventListener(evt, () => {
        if (lb.playing && !lb.paused) markActivity();
      }, { passive: true });
    });
  }

  /* ───────────── 15. Upload Modal & Processing ───────────── */
  function syncUploadUI() {
    const n = state.pending.length;
    selectedCount.textContent = String(n);
    uploadSelected.hidden = n === 0;
    confirmUpload.disabled = n === 0 || state.uploading;
    const label = confirmUpload.querySelector('span');
    if (label) label.textContent = n ? `加入相册（${n} 张）` : '加入相册';
  }

  function renderPreview() {
    previewGrid.innerHTML = state.pending.map(item => `
      <div class="preview-item" data-pending-id="${escapeHtml(item.id)}">
        <img src="${item.url}" alt="${escapeHtml(item.name)}">
        <span class="preview-item__name">${escapeHtml(item.name)}</span>
        <button class="preview-item__remove" type="button" data-remove-pending="${escapeHtml(item.id)}" aria-label="移除 ${escapeHtml(item.name)}">
          <svg><use href="#i-close"></use></svg>
        </button>
      </div>`).join('');
    syncUploadUI();
  }

  function clearPending() {
    state.pending.forEach(item => { try { URL.revokeObjectURL(item.url); } catch { /* ignore */ } });
    state.pending = [];
    previewGrid.innerHTML = '';
    syncUploadUI();
  }

  function addFiles(fileList) {
    const incoming = Array.from(fileList || []).filter(f => f && f.type && f.type.startsWith('image/'));
    const ignored = Array.from(fileList || []).length - incoming.length;
    if (!incoming.length) {
      showToast(ignored ? '这些文件不是可识别的图片格式' : '没有选择到照片');
      return;
    }
    const room = 30 - state.pending.length;
    if (room <= 0) { showToast('一次最多放入 30 张照片'); return; }
    let accepted = incoming;
    if (incoming.length > room) {
      accepted = incoming.slice(0, room);
      showToast(`一次最多 30 张，已保留前 ${room} 张`, 3200);
    } else if (ignored > 0) {
      showToast(`已忽略 ${ignored} 个非图片文件`, 2600);
    }
    accepted.forEach(file => {
      state.pending.push({
        id: `pending-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        file,
        url: URL.createObjectURL(file),
        name: file.name || 'photo'
      });
    });
    renderPreview();
  }

  function openUploadModal({ reset = true } = {}) {
    if (state.modalOpen) return;
    if (state.menuOpen) closeMenu({ restoreFocus: false });
    state.lastModalFocus = document.activeElement;
    if (reset) clearPending();
    state.modalOpen = true;
    modal.classList.add('is-open');
    modal.setAttribute('aria-hidden', 'false');
    modal.inert = false;
    syncBodyLock();
    modalPanel.scrollTop = 0;
    setTimeout(() => {
      if (state.modalOpen) (state.pending.length ? confirmUpload : dropzone).focus({ preventScroll: true });
    }, 140);
  }

  function closeUploadModal({ restoreFocus = true } = {}) {
    if (!state.modalOpen || state.uploading) return;
    state.modalOpen = false;
    modal.classList.remove('is-open');
    modal.setAttribute('aria-hidden', 'true');
    modal.inert = true;
    dropzone.classList.remove('is-dragover');
    clearPending();
    syncBodyLock();
    if (restoreFocus && state.lastModalFocus && document.contains(state.lastModalFocus)) {
      state.lastModalFocus.focus({ preventScroll: true });
    }
    state.lastModalFocus = null;
  }

  function loadImageFromUrl(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('image decode failed'));
      img.src = url;
    });
  }

  function cleanTitle(filename, index) {
    const base = String(filename || '').replace(/\.[^.]+$/, '').replace(/[_]+/g, ' ').trim();
    const generic = /^(img|dsc|dscn|pxl|photo|image|pic|screenshot|mmexport|wx|wechat|微信图片|截屏|屏幕截图)[\s_-]*[\d\w-]*$/i;
    if (!base || generic.test(base)) return `我们的瞬间 ${pad2(state.photos.filter(p => p.custom).length + index + 1)}`;
    return base.length > 22 ? `${base.slice(0, 22)}…` : base;
  }

  async function fileToPhoto(item, index) {
    const img = await loadImageFromUrl(item.url);
    const natW = img.naturalWidth || img.width;
    const natH = img.naturalHeight || img.height;
    if (!natW || !natH) throw new Error('empty image');
    const maxDim = 1800;
    const scale = Math.min(1, maxDim / Math.max(natW, natH));
    const w = Math.max(1, Math.round(natW * scale));
    const h = Math.max(1, Math.round(natH * scale));
    const canvas = document.createElement('canvas');
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#f2ede3';
    ctx.fillRect(0, 0, w, h);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, 0, 0, w, h);
    const dataUrl = canvas.toDataURL('image/jpeg', 0.86);
    if (!dataUrl || dataUrl.length < 100) throw new Error('encode failed');

    const nth = state.photos.filter(p => p.custom).length + index + 1;
    const title = cleanTitle(item.file.name, index);
    const ratio = natW / natH;
    const mtime = item.file.lastModified ? new Date(item.file.lastModified) : new Date();
    const photo = {
      id: `u-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      src: dataUrl,
      title,
      en: `Our Roll · ${pad2(nth)}`,
      chapter: 'mine',
      location: '我们的胶卷',
      date: formatDate(mtime),
      time: '',
      ratio,
      cardRatio: clamp(ratio, 0.68, 1.62),
      ratioLabel: aspectLabel(natW, natH),
      camera: '本地照片 · 已压缩存储',
      alt: `我们的胶卷照片：${title}`,
      desc: '由我们放入的私人记忆。愿它在这里，被好好珍藏。',
      custom: true,
      createdAt: Date.now() + index
    };
    try {
      await dbPut({ ...photo });
      photo._persisted = true;
    } catch (err) {
      photo._persisted = false;
    }
    return photo;
  }

  async function confirmUploadAction() {
    if (state.uploading || !state.pending.length) return;
    state.uploading = true;
    confirmUpload.classList.add('is-busy');
    syncUploadUI();
    const label = confirmUpload.querySelector('span');
    if (label) label.textContent = '正在装订成册…';
    const items = state.pending.slice();
    const succeeded = [];
    let failed = 0;

    for (let i = 0; i < items.length; i++) {
      try {
        // sequential processing keeps peak memory low for large batches
        const photo = await fileToPhoto(items[i], i);
        succeeded.push(photo);
      } catch (err) {
        failed++;
      }
    }

    state.uploading = false;
    confirmUpload.classList.remove('is-busy');

    if (!succeeded.length) {
      syncUploadUI();
      showToast('这些照片暂时无法读取，请换几张试试', 3200);
      return;
    }

    succeeded.forEach(photo => {
      const persisted = photo._persisted;
      delete photo._persisted;
      state.photos.push(photo);
      if (persisted === false) photo._persistedFailed = true;
    });

    const persistFailed = succeeded.some(p => p._persistedFailed);
    succeeded.forEach(p => delete p._persistedFailed);

    updateCounts();
    state.filter = 'mine';
    state.favOnly = false;
    syncFilterUI();
    renderGallery();

    // close modal without revoking URLs before we're done
    closeUploadModal({ restoreFocus: false });
    if (failed > 0) showToast(`已加入 ${succeeded.length} 张 · ${failed} 张读取失败`, 3200);
    else if (persistFailed) showToast(`已加入 ${succeeded.length} 张 · 仅在本次浏览有效（本地存储不可用）`, 3600);
    else showToast(`已把 ${succeeded.length} 张照片放进我们的相册`, 2800);

    setTimeout(() => {
      $('#gallery').scrollIntoView({ behavior: prefersReduced ? 'auto' : 'smooth', block: 'start' });
    }, 280);
  }

  async function removeCustomPhoto(id) {
    const photo = findPhoto(id);
    if (!photo || !photo.custom) return;
    await dbDelete(id);
    state.photos = state.photos.filter(p => p.id !== id);
    state.favorites.delete(id);
    saveFavorites();
    updateCounts();

    if (lb.open) {
      const currentIndex = lb.index;
      const currentId = lbCurrentPhoto() ? lbCurrentPhoto().id : null;
      lb.list = lb.list.filter(p => p.id !== id);
      state.needsGalleryRefresh = true;
      if (!lb.list.length) {
        closeLightbox();
      } else {
        const nextIndex = currentId === id ? Math.min(currentIndex, lb.list.length - 1) : lb.list.findIndex(p => p.id === currentId);
        buildLightboxChrome();
        showLightboxPhoto(nextIndex < 0 ? 0 : nextIndex, { direction: 0 });
      }
    } else {
      renderGallery();
    }
    showToast('已从相册移出这张照片', 2200);
  }

  function initUpload() {
    // triggers across page
    document.addEventListener('click', e => {
      const openBtn = e.target.closest('[data-open-upload]');
      if (openBtn) { e.preventDefault(); openUploadModal({ reset: true }); return; }
      const closeBtn = e.target.closest('[data-close-upload]');
      if (closeBtn) { e.preventDefault(); closeUploadModal(); return; }
      const removeBtn = e.target.closest('[data-remove-pending]');
      if (removeBtn) {
        const pid = removeBtn.dataset.removePending;
        const idx = state.pending.findIndex(p => p.id === pid);
        if (idx >= 0) {
          try { URL.revokeObjectURL(state.pending[idx].url); } catch { /* ignore */ }
          state.pending.splice(idx, 1);
          renderPreview();
        }
      }
    });

    modalPanel.querySelectorAll('[data-close-upload]').forEach(el => {
      if (el.classList.contains('modal__backdrop')) el.addEventListener('click', () => closeUploadModal());
    });

    dropzone.addEventListener('click', e => {
      if (e.target === fileInput) return;
      fileInput.click();
    });
    dropzone.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
    });
    fileInput.addEventListener('change', () => {
      addFiles(fileInput.files);
      fileInput.value = '';
    });

    clearSelected.addEventListener('click', clearPending);
    confirmUpload.addEventListener('click', confirmUploadAction);

    // Drag & drop on modal dropzone
    ['dragenter', 'dragover'].forEach(evt => {
      dropzone.addEventListener(evt, e => { e.preventDefault(); e.stopPropagation(); dropzone.classList.add('is-dragover'); });
    });
    ['dragleave', 'dragend'].forEach(evt => {
      dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.remove('is-dragover'); });
    });
    dropzone.addEventListener('drop', e => {
      e.preventDefault(); e.stopPropagation();
      dropzone.classList.remove('is-dragover');
      if (e.dataTransfer && e.dataTransfer.files) addFiles(e.dataTransfer.files);
    });

    // Closing section drop area
    closingDrop.addEventListener('click', () => openUploadModal({ reset: true }));
    closingDrop.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openUploadModal({ reset: true }); }
    });
    ['dragenter', 'dragover'].forEach(evt => {
      closingDrop.addEventListener(evt, e => { e.preventDefault(); e.stopPropagation(); closingDrop.classList.add('is-dragover'); });
    });
    ['dragleave', 'dragend'].forEach(evt => {
      closingDrop.addEventListener(evt, e => { e.preventDefault(); closingDrop.classList.remove('is-dragover'); });
    });
    closingDrop.addEventListener('drop', e => {
      e.preventDefault(); e.stopPropagation();
      closingDrop.classList.remove('is-dragover');
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
        openUploadModal({ reset: true });
        addFiles(e.dataTransfer.files);
      }
    });

    // Stop browser from navigating to files dropped outside upload zones
    window.addEventListener('dragover', e => {
      if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files')) e.preventDefault();
    });
    window.addEventListener('drop', e => {
      if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files')) e.preventDefault();
    });
  }

  /* ───────────── 16. Global Click / Keyboard / Resize Binding ───────────── */
  function initGlobalEvents() {
    // Delegated clicks
    document.addEventListener('click', e => {
      const favBtn = e.target.closest('[data-fav]');
      if (favBtn) {
        e.preventDefault(); e.stopPropagation();
        toggleFavorite(favBtn.dataset.fav);
        return;
      }
      const openCard = e.target.closest('[data-open-card]');
      if (openCard) {
        e.preventDefault();
        const id = openCard.dataset.openCard;
        openLightboxByCard(id);
        return;
      }
      const openPhoto = e.target.closest('[data-open-photo]');
      if (openPhoto && !openPhoto.closest('.lightbox')) {
        e.preventDefault();
        openLightboxByRef(openPhoto.dataset.openPhoto);
        return;
      }
      const filterBtn = e.target.closest('[data-filter]');
      if (filterBtn) {
        if (filterBtn.dataset.filter === 'mine' && state.photos.filter(p => p.custom).length === 0) {
          state.filter = 'mine'; state.favOnly = false; syncFilterUI(); renderGallery();
        } else {
          setFilter(filterBtn.dataset.filter);
        }
        return;
      }
      const viewBtn = e.target.closest('[data-view]');
      if (viewBtn) {
        const view = viewBtn.dataset.view;
        if (view === state.view) return;
        state.view = view;
        $$('.view-switch button').forEach(b => b.classList.toggle('is-active', b.dataset.view === view));
        galleryGrid.classList.toggle('is-contact', view === 'contact');
        layoutGallery();
        // re-check reveal for cards that may have shifted into view
        $$('.photo-card:not(.is-visible)', galleryGrid).forEach(card => {
          const r = card.getBoundingClientRect();
          if (r.top < window.innerHeight * 0.94) card.classList.add('is-visible');
          else if (cardObserver) cardObserver.observe(card);
        });
        return;
      }
      const playChapter = e.target.closest('[data-play-chapter]');
      if (playChapter) {
        e.preventDefault();
        startSlideshow(playChapter.dataset.playChapter);
        return;
      }
      const playStart = e.target.closest('[data-start-slideshow]');
      if (playStart) {
        e.preventDefault();
        if (state.menuOpen) closeMenu({ restoreFocus: false });
        startSlideshow(playStart.dataset.startSlideshow);
        return;
      }
      const jump = e.target.closest('[data-filter-jump]');
      if (jump) {
        e.preventDefault();
        setFilter(jump.dataset.filterJump, { scroll: true });
        return;
      }
      const soundBtn = e.target.closest('#soundToggle, [data-sound-toggle]');
      if (soundBtn) {
        e.preventDefault();
        Ambient.toggle();
        return;
      }
      const menuLink = e.target.closest('.mobile-menu__nav a');
      if (menuLink) {
        closeMenu({ restoreFocus: false });
      }
    });

    favFilter.addEventListener('click', () => {
      state.favOnly = !state.favOnly;
      syncFilterUI();
      renderGallery();
      if (state.favOnly && state.favorites.size === 0) {
        showToast('还没有心动 · 点照片右上角的小红心即可收藏', 2800);
      }
    });

    emptyAction.addEventListener('click', () => {
      if (state.emptyAction === 'upload') {
        openUploadModal({ reset: true });
      } else {
        state.filter = 'all';
        state.favOnly = false;
        syncFilterUI();
        renderGallery();
      }
    });

    menuToggle.addEventListener('click', openMenu);
    menuClose.addEventListener('click', () => closeMenu());
    $$('.mobile-menu__nav a').forEach(a => a.addEventListener('click', () => closeMenu({ restoreFocus: false })));

    // Keyboard activation for non-button role=button elements
    document.addEventListener('keydown', e => {
      if (e.key !== 'Enter' && e.key !== ' ') return;
      const target = e.target instanceof Element ? e.target : null;
      if (!target) return;
      if (target.matches('figure[role="button"], .arch-frame[role="button"], .photo-card__media[role="button"]')) {
        // photo-card__media contains nested fav button; let the button handle itself
        if (target.closest('button') && target.matches('button')) return;
        e.preventDefault();
        target.click();
      }
    });

    // Modal drag/drop & outside click

    // Resize observer for masonry
    if ('ResizeObserver' in window) {
      let lastW = galleryGrid.clientWidth;
      const ro = new ResizeObserver(() => {
        const w = galleryGrid.clientWidth;
        if (Math.abs(w - lastW) > 1) { lastW = w; scheduleLayout(); }
      });
      ro.observe(galleryGrid.parentElement);
    } else {
      window.addEventListener('resize', scheduleLayout);
    }
    window.addEventListener('load', () => { scheduleLayout(); updateScrollEffects(); });
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(() => scheduleLayout()).catch(() => {});
    }

    // Global keydown
    document.addEventListener('keydown', e => {
      // Focus traps
      if (e.key === 'Tab') {
        if (state.modalOpen) { trapFocus(e, modalPanel); return; }
        if (lb.open) { trapFocus(e, lbEl); return; }
        if (state.menuOpen) { trapFocus(e, mobileMenu); return; }
      }
      if (e.key === 'Escape') {
        if (state.modalOpen) { e.preventDefault(); closeUploadModal(); return; }
        if (lb.open) {
          e.preventDefault();
          if (lb.info) setInfo(false);
          else if (lb.playing) exitPlayMode();
          else closeLightbox();
          return;
        }
        if (state.menuOpen) { e.preventDefault(); closeMenu(); return; }
        return;
      }
      if (state.modalOpen) return;
      if (!lb.open) return;

      // Ignore shortcuts when typing in inputs (none in lightbox, but future-proof)
      if (e.target instanceof HTMLElement && /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;

      switch (e.key) {
        case 'ArrowRight':
          e.preventDefault();
          showLightboxPhoto(lb.index + 1, { direction: 1 });
          markActivity();
          break;
        case 'ArrowLeft':
          e.preventDefault();
          showLightboxPhoto(lb.index - 1, { direction: -1 });
          markActivity();
          break;
        case ' ':
          e.preventDefault();
          togglePlayPause();
          break;
        case 'Home':
          e.preventDefault();
          showLightboxPhoto(0, { direction: -1 });
          markActivity();
          break;
        case 'End':
          e.preventDefault();
          showLightboxPhoto(lb.list.length - 1, { direction: 1 });
          markActivity();
          break;
        default: {
          const k = e.key.toLowerCase();
          if (k === 'f') { const p = lbCurrentPhoto(); if (p) toggleFavorite(p.id); markActivity(); }
          else if (k === 'i') { setInfo(!lb.info); markActivity(); }
          else if (k === 'm') { togglePlayPause(); }
        }
      }
    });

    // Mark zoom hint as read after first interaction
    lbEl.addEventListener('pointerdown', () => lbZoomHint.classList.add('is-hidden'), { once: true });
    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll, { passive: true });
  }

  /* ───────────── 17. Init ───────────── */
  function initStaticA11y() {
    lbEl.inert = true;
    modal.inert = true;
    mobileMenu.inert = true;
    lbInfo.inert = true;
    // ensure hero elements are keyboard-operable role=button (already in markup)
    $$('[data-open-photo][role="button"]').forEach(el => { el.tabIndex = 0; });
  }

  function initMarquee() {
    if (!marqueeTrack) return;
    const group = marqueeTrack.firstElementChild;
    if (!group) return;
    marqueeTrack.appendChild(group.cloneNode(true));
    marqueeTrack.appendChild(group.cloneNode(true));
  }

  function init() {
    initStaticA11y();
    initMarquee();
    renderChapters();
    renderGallery();
    updateCounts();
    syncFilterUI();
    initRevealObserver();
    initHeroParallax();
    initCursor();
    initLightboxInteractions();
    initUpload();
    initGlobalEvents();
    updateScrollEffects();
    runPreloader();
    loadCustomPhotos();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
