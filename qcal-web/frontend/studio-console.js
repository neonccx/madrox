/* A console presentation of the same workspace; it does not open an OS shell. */
(function () {
  'use strict';
  const button = document.getElementById('view-toggle');
  const input = document.getElementById('input');
  function setMode(consoleMode) {
    document.body.classList.toggle('console-mode',consoleMode);
    button.textContent = consoleMode ? '图形模式' : 'CLI 模式';
    button.setAttribute('aria-pressed',String(consoleMode));
    document.querySelector('.chathead h1').textContent = consoleMode ? 'Madrox CLI' : '对话';
    input.placeholder = consoleMode ? '输入校准指令或 /help' : '输入实验指令，或询问当前结果…';
    sessionStorage.setItem('qcal-view',consoleMode ? 'cli' : 'gui');
  }
  window.QcalConsole = {
    localCommand(value) {
      if (value === '/gui' || value === '/cli') { setMode(value === '/cli'); return true; }
      return false;
    }
  };
  button.onclick = () => setMode(!document.body.classList.contains('console-mode'));
  setMode(sessionStorage.getItem('qcal-view') === 'cli');
})();
