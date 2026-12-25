/*
 * The specification of the bus: the picture gets dark, and the values stand right on it. The bus behind them can still
 * be turned by hand, except where the text is higher than the window and has to scroll.
 */

/**
 * Makes the specification work. Returns the function that opens and closes it: `true` opens, `false` closes, and
 * without a value it changes to the other state.
 */
export function addInfo() {
  const info = document.getElementById('info');
  const text = document.getElementById('text');
  const button = document.getElementById('facts');
  let isOpen = false;
  let focusedBefore;               // the element that had the focus before the specification opened

  /**
   * Opens or closes the specification and moves the focus into it or back.
   */
  function toggleInfo(shouldOpen = !isOpen) {
    if (shouldOpen === isOpen) {
      return;
    }
    isOpen = shouldOpen;
    info.classList.toggle('open', isOpen);
    button.setAttribute('aria-expanded', isOpen);
    if (isOpen) {
      focusedBefore = document.activeElement;
      text.scrollTop = 0;
      text.focus({ preventScroll: true });       // the arrow keys scroll it
    } else if (info.contains(document.activeElement)) {
      if (focusedBefore === document.body) {
        text.blur();
      } else {
        focusedBefore.focus();
      }
    }
  }

  /**
   * Shows an arrow at the lower edge while there is more to read.
   */
  function updateScrollHints() {
    const canScroll = text.scrollHeight > text.clientHeight + 1;
    const hiddenBelow = text.scrollHeight - text.clientHeight - text.scrollTop;
    info.classList.toggle('scrolls', canScroll);
    // The Tab key must find its way back to text that scrolls
    text.tabIndex = canScroll ? 0 : -1;
    info.classList.toggle('more', hiddenBelow > 12);
  }
  new ResizeObserver(updateScrollHints).observe(text);
  text.addEventListener('scroll', updateScrollHints, { passive: true });

  let press;                       // the last pointerdown event
  window.addEventListener('pointerdown', (e) => {
    press = e;
    info.classList.remove('keys');
  }, { capture: true });
  /*
   * The frame around the text is only for the keyboard; browsers would show it after a tap too, as the page itself sets
   * the focus.
   */
  window.addEventListener('keydown', () => { info.classList.add('keys'); }, { capture: true });
  /*
   * A click on the picture or the text closes it, but turning the bus does not. iPhones send no click to an element
   * without its own listener.
   */
  for (const part of [document.getElementById('view'), text]) {
    part.addEventListener('click', (e) => {
      if (press && Math.hypot(e.clientX - press.clientX, e.clientY - press.clientY) <= 4) {
        toggleInfo(false);
      }
    });
  }
  return toggleInfo;
}
