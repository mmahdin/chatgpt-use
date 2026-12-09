// Only the latest user turn's generated-image card, never reference images,
// sidebar toasts, older turns, or gallery thumbnails. This function is embedded
// in both the read-only poll and the revalidation immediately before fetching.
const __cguNativeImages = () => {
  const visible = e => !!e && e.getClientRects().length > 0 &&
    !e.closest('[hidden],[aria-hidden="true"],[inert]') &&
    getComputedStyle(e).visibility !== 'hidden';
  const mains = [...document.querySelectorAll('main')].filter(visible);
  const main = mains.length===1 ? mains[0] : null;
  const empty = {user_id:null, cards:0, pending:0, assets:[], nodes:[]};
  if (!main) return empty;
  const users = __cguUsers().filter(u => main.contains(u) && visible(u));
  const user = users[users.length-1];
  if (!user) return empty;
  const group = user.closest('[data-turn-key]');
  const bubble = user.matches('[data-turn-key]') ? user.querySelector(
    '[data-user-message-bubble],[data-message-author-role="user"], [data-content-search-unit-key$=":user"], [data-chatgpt-search-unit-key$=":user"]') : user;
  if (!bubble) return empty;
  // Match the exact identity convention used by the submission receipt.
  const key = user.getAttribute('data-turn-key');
  const unit = user.getAttribute('data-content-search-unit-key') || user.getAttribute('data-chatgpt-search-unit-key');
  const turn = user.closest('[data-turn-id]');
  const user_id = key ? 'group:'+key : unit ? 'unit:'+unit : turn?.getAttribute('data-turn-id') || null;
  const eligible = card => {
    if (!visible(card) || card.closest('form,[data-message-author-role="user"],[data-user-message-bubble],[data-content-search-unit-key$=":user"],[data-chatgpt-search-unit-key$=":user"]')) return false;
    if (group && card.closest('[data-turn-key]') !== group) return false;
    if (!(bubble.compareDocumentPosition(card) & Node.DOCUMENT_POSITION_FOLLOWING) || bubble.contains(card)) return false;
    if (!group) {
      const container = card.closest('[data-turn-id], section[data-testid^="conversation-turn-"], article');
      if (!card.closest('[data-message-author-role="assistant"],[data-conversation-role="assistant"]') &&
          !(container && container.querySelector('[data-message-author-role="assistant"],[data-conversation-role="assistant"],[data-chatgpt-agent-turn-start]'))) return false;
    }
    return true;
  };
  const galleries = [...main.querySelectorAll('[data-testid="generated-image-gallery"]')].filter(eligible);
  const previews = [...main.querySelectorAll('[data-testid="generated-image-preview"]')].filter(eligible);
  const cards = [...galleries, ...previews.filter(p=>!galleries.some(g=>g.contains(p)))];
  const nodes = [], assets = [], seen = new Set();
  let pending = 0;
  // Fingerprint a DOM source without carrying a signed URL out of the browser.
  // Exact source is re-read from the same card before fetching. This key is for
  // render-stability, not for authenticity; the actual bytes have SHA-256.
  const keyOf = s => {
    let h = 14695981039346656037n;
    for (let i=0;i<s.length;i++) h=BigInt.asUintN(64,(h^BigInt(s.charCodeAt(i)))*1099511628211n);
    return h.toString(16).padStart(16,'0')+':'+s.length;
  };
  for (const card of cards) {
    const candidates = [...card.querySelectorAll('img')].filter(i =>
      i.closest('[data-testid="generated-image-preview"]') && visible(i) &&
      i.getBoundingClientRect().width >= 96 && i.getBoundingClientRect().height >= 96 &&
      !i.closest('form,[data-user-message-bubble],[data-message-author-role="user"]'));
    if (card.matches('[aria-busy="true"]') || card.querySelector('[aria-busy="true"],[role="progressbar"]') || !candidates.length || candidates.some(i=>!i.complete || i.naturalWidth<256 || i.naturalHeight<256)) {pending++;continue;}
    for (const img of candidates) {
      const src = img.currentSrc || img.src;
      if (!src || seen.has(src)) continue;
      seen.add(src);
      nodes.push(img);
      assets.push({key:keyOf(src),width:img.naturalWidth,height:img.naturalHeight});
    }
  }
  return {user_id,cards:cards.length,pending,assets,nodes};
};
const __cguImagePublicState = () => {
  const {nodes,...state}=__cguNativeImages();
  return state;
};
