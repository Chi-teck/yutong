// The specification of the bus: the picture gets dark, and the values stand right on it. The bus behind them can still be turned by hand, except
// where the text is higher than the window and has to scroll.
export function addInfo() {
  const info = document.getElementById('info');
  const text = document.getElementById('text');
  const button = document.getElementById('facts');
  let open = false;
  let cameFrom;                    // what had the focus before

  function toggle(wanted = !open) {
    if (wanted === open) return;
    open = wanted;
    info.classList.toggle('open', open);
    button.setAttribute('aria-expanded', open);
    if (open) {
      cameFrom = document.activeElement;
      text.scrollTop = 0;
      text.focus({ preventScroll: true });       // the arrow keys scroll it
    } else if (info.contains(document.activeElement)) {
      if (cameFrom === document.body) text.blur();
      else cameFrom.focus();
    }
  }

  // An arrow at the lower edge shows that there is more to read
  function showMore() {
    const scrolls = text.scrollHeight > text.clientHeight + 1;
    info.classList.toggle('scrolls', scrolls);
    text.tabIndex = scrolls ? 0 : -1;            // the Tab key must find its way back to text that scrolls
    info.classList.toggle('more', text.scrollHeight - text.clientHeight - text.scrollTop > 12);
  }
  new ResizeObserver(showMore).observe(text);
  text.addEventListener('scroll', showMore, { passive: true });

  // A click on the picture or the text closes it, but turning the bus does not. iPhones send no click to an element without its own listener
  let from;
  window.addEventListener('pointerdown', (e) => {
    from = e;
    info.classList.remove('keys');
  }, { capture: true });
  // The frame around the text is only for the keyboard; browsers would show it after a tap too, as the page itself sets the focus
  window.addEventListener('keydown', () => info.classList.add('keys'), { capture: true });
  for (const part of [document.getElementById('view'), text]) {
    part.addEventListener('click', (e) => { if (from && Math.hypot(e.clientX - from.clientX, e.clientY - from.clientY) <= 4) toggle(false); });
  }
  return toggle;
}
