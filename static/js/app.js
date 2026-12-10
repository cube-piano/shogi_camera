const boardEl = document.getElementById('board');
const handsEl = document.getElementById('hands');
const sfenEl = document.getElementById('sfen');
const photoEl = document.getElementById('photo');
const takePhotoBtn = document.getElementById('takePhoto');
const submitBoardBtn = document.getElementById('submitBoard');
const recognitionEl = document.getElementById('recognition');
const datasetStatusEl = document.getElementById('datasetStatus');

const labels = {
  K: '玉', R: '飛', B: '角', G: '金', S: '銀', N: '桂', L: '香', P: '歩',
  '+R': '龍', '+B': '馬', '+S': '全', '+N': '圭', '+L': '杏', '+P': 'と',
};
const handTypes = ['R', 'B', 'G', 'S', 'N', 'L', 'P'];
const boardTypes = ['K', ...handTypes, '+R', '+B', '+S', '+N', '+L', '+P'];

let board = Array.from({ length: 9 }, () => Array(9).fill(null));
let hands = { b: {}, w: {} };
let turn = 'b';
let pickTarget = null;
let flipped = false;
let currentPhoto = null;
let submittingBoard = false;
let boardDirty = false;
let boardDetected = false;

function pieceName(piece) {
  if (!piece || piece === '?') return piece || '';
  return labels[piece.toUpperCase()] || '?';
}

function renderBoard() {
  boardEl.replaceChildren();
  for (let visibleRow = 0; visibleRow < 9; visibleRow += 1) {
    for (let visibleColumn = 0; visibleColumn < 9; visibleColumn += 1) {
      const row = flipped ? 8 - visibleRow : visibleRow;
      const column = flipped ? 8 - visibleColumn : visibleColumn;
      const value = board[row][column];
      const button = document.createElement('button');
      button.className = `square${value ? '' : ' empty'}${value === '?' ? ' uncertain' : ''}`;
      button.setAttribute('aria-label', `${row + 1}段 ${9 - column}筋 ${value ? pieceName(value) : '空き'}`);
      if (value) {
        const span = document.createElement('span');
        span.className = 'piece';
        span.textContent = pieceName(value);
        if (value.startsWith('+')) {
          const mark = document.createElement('span');
          mark.className = 'promoted';
          mark.textContent = '+';
          button.append(mark);
        }
        button.append(span);
      } else {
        button.textContent = '·';
      }
      if (flipped !== Boolean(value && value !== '?' && value === value.toLowerCase())) {
        button.style.transform = 'rotate(180deg)';
      }
      button.addEventListener('click', () => openPicker({ type: 'board', row, column }));
      boardEl.append(button);
    }
  }
  updateSfen();
}

function renderHands() {
  handsEl.replaceChildren();
  for (const side of ['b', 'w']) {
    const box = document.createElement('div');
    box.className = 'hand';
    const title = document.createElement('div');
    title.className = 'hand-title';
    title.textContent = side === 'b' ? '☗ 先手の持ち駒' : '☖ 後手の持ち駒';
    box.append(title);

    const row = document.createElement('div');
    row.className = 'hand-row';
    for (const type of handTypes) {
      const count = hands[side][type] || 0;
      if (!count) continue;
      const item = document.createElement('span');
      item.className = 'hand-piece';
      const name = document.createElement('span');
      name.textContent = labels[type];
      const countLabel = document.createElement('span');
      countLabel.className = 'count';
      countLabel.textContent = count;
      const plus = document.createElement('button');
      plus.type = 'button';
      plus.textContent = '+';
      plus.setAttribute('aria-label', `${labels[type]}を増やす`);
      plus.onclick = () => changeHandCount(side, type, 1);
      const minus = document.createElement('button');
      minus.type = 'button';
      minus.textContent = '−';
      minus.setAttribute('aria-label', `${labels[type]}を減らす`);
      minus.onclick = () => changeHandCount(side, type, -1);
      item.append(name, countLabel, plus, minus);
      row.append(item);
    }
    box.append(row);

    const add = document.createElement('button');
    add.className = 'hand-add';
    add.textContent = '＋ 持ち駒を追加';
    add.onclick = () => openPicker({ type: 'hand', side });
    box.append(add);
    handsEl.append(box);
  }
  updateSfen();
}

function changeHandCount(side, type, change) {
  const next = (hands[side][type] || 0) + change;
  if (next <= 0) delete hands[side][type];
  else hands[side][type] = next;
  boardDirty = true;
  renderHands();
}

function updateSfen() {
  const uncertain = board.flat().filter((piece) => piece === '?').length;
  const copyButton = document.getElementById('copy');
  if (uncertain) {
    sfenEl.textContent = `未確定のマスが ${uncertain} 個あります。盤面を確認してください。`;
    copyButton.disabled = true;
    updateSubmitButton(uncertain);
    return;
  }
  const ranks = board.map((rank) => {
    let result = '';
    let empty = 0;
    for (const piece of rank) {
      if (!piece) {
        empty += 1;
        continue;
      }
      if (empty) {
        result += empty;
        empty = 0;
      }
      result += piece;
    }
    if (empty) result += empty;
    return result;
  }).join('/');

  let hand = '';
  for (const side of ['b', 'w']) {
    for (const type of handTypes) {
      const count = hands[side][type] || 0;
      if (count) hand += `${count > 1 ? count : ''}${side === 'b' ? type : type.toLowerCase()}`;
    }
  }
  sfenEl.textContent = `sfen ${ranks} ${turn} ${hand || '-'} 1`;
  copyButton.disabled = false;
  updateSubmitButton(0);
}

function updateSubmitButton(uncertain = board.flat().filter((piece) => piece === '?').length) {
  submitBoardBtn.disabled = !currentPhoto || !boardDetected || !boardDirty || uncertain > 0 || submittingBoard;
}

function openPicker(target) {
  pickTarget = target;
  const content = document.getElementById('pickerContent');
  content.replaceChildren();
  document.getElementById('pickerTitle').textContent = target.type === 'hand'
    ? (target.side === 'b' ? '☗ 先手の持ち駒を追加' : '☖ 後手の持ち駒を追加')
    : '駒を選択';

  if (target.type === 'board') {
    const empty = document.createElement('button');
    empty.className = 'pick empty-pick';
    empty.textContent = '空きにする';
    empty.onclick = () => choosePiece(null);
    content.append(empty);
  }

  const sides = target.type === 'hand' ? [target.side] : ['b', 'w'];
  for (const side of sides) {
    const group = document.createElement('div');
    group.className = 'picker-group';
    const caption = document.createElement('div');
    caption.className = 'picker-label';
    caption.textContent = side === 'b' ? '☗ 先手の駒' : '☖ 後手の駒';
    group.append(caption);

    const grid = document.createElement('div');
    grid.className = 'picker-grid';
    const choices = target.type === 'hand' ? handTypes : boardTypes;
    for (const base of choices) {
      const button = document.createElement('button');
      button.className = 'pick';
      button.innerHTML = `${pieceName(base)}<small>${base}</small>`;
      button.onclick = () => choosePiece(side === 'b' ? base : base.toLowerCase());
      grid.append(button);
    }
    group.append(grid);
    content.append(group);
  }
  document.getElementById('pickerBackdrop').classList.add('open');
}

function choosePiece(piece) {
  if (pickTarget?.type === 'board') {
    const { row, column } = pickTarget;
    board[row][column] = piece;
    boardDirty = true;
  } else if (pickTarget?.type === 'hand' && piece) {
    const base = piece.replace('+', '').toUpperCase();
    hands[pickTarget.side][base] = (hands[pickTarget.side][base] || 0) + 1;
    boardDirty = true;
  }
  document.getElementById('pickerBackdrop').classList.remove('open');
  renderBoard();
  renderHands();
}

document.getElementById('closePicker').onclick = () => {
  document.getElementById('pickerBackdrop').classList.remove('open');
};
document.getElementById('pickerBackdrop').addEventListener('click', (event) => {
  if (event.target.id === 'pickerBackdrop') event.currentTarget.classList.remove('open');
});

document.getElementById('turnB').onclick = () => setTurn('b');
document.getElementById('turnW').onclick = () => setTurn('w');
function setTurn(side) {
  turn = side;
  boardDirty = true;
  document.getElementById('turnB').classList.toggle('active', side === 'b');
  document.getElementById('turnW').classList.toggle('active', side === 'w');
  updateSfen();
}

document.getElementById('flip').onclick = () => {
  flipped = !flipped;
  renderBoard();
};

function legacyClipboardCopy(text) {
  const field = document.createElement('textarea');
  field.value = text;
  field.setAttribute('readonly', '');
  field.style.position = 'fixed';
  field.style.left = '-10000px';
  field.style.top = '0';
  document.body.append(field);
  field.focus();
  field.select();
  field.setSelectionRange(0, field.value.length);
  let copied = false;
  try {
    copied = document.execCommand('copy');
  } catch {
    copied = false;
  }
  field.remove();
  return copied;
}

function showCopyResult(copied) {
  const button = document.getElementById('copy');
  button.textContent = copied ? 'コピーしました' : 'コピーできません';
  setTimeout(() => { button.textContent = 'コピー'; }, 1600);
}

document.getElementById('copy').onclick = async () => {
  const text = sfenEl.textContent;
  if (!window.isSecureContext || !navigator.clipboard?.writeText) {
    showCopyResult(legacyClipboardCopy(text));
    return;
  }
  try {
    await navigator.clipboard.writeText(text);
    showCopyResult(true);
  } catch {
    showCopyResult(legacyClipboardCopy(text));
  }
};

async function normalizePhoto(file) {
  let bitmap;
  if ('createImageBitmap' in window) {
    try {
      bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
    } catch {
      bitmap = null;
    }
  }
  if (!bitmap) {
    bitmap = await new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => {
        URL.revokeObjectURL(image.src);
        resolve(image);
      };
      image.onerror = reject;
      image.src = URL.createObjectURL(file);
    });
  }
  const scale = Math.min(1, 2400 / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(bitmap.width * scale);
  canvas.height = Math.round(bitmap.height * scale);
  canvas.getContext('2d').drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  if (typeof bitmap.close === 'function') bitmap.close();
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error('写真を変換できませんでした')), 'image/jpeg', 0.9);
  });
}

async function sendPhoto(file) {
  takePhotoBtn.disabled = true;
  takePhotoBtn.textContent = '写真を読み込んでいます…';
  recognitionEl.style.display = 'block';
  recognitionEl.style.color = 'var(--accent)';
  recognitionEl.textContent = '写真の向きを整えて、PCへ送信しています。';
  submitBoardBtn.disabled = true;
  boardDirty = false;
  boardDetected = false;
  datasetStatusEl.textContent = '';
  datasetStatusEl.style.display = 'none';

  try {
    currentPhoto = await normalizePhoto(file);
    const response = await fetch('/api/recognize', {
      method: 'POST',
      headers: { 'Content-Type': 'image/jpeg' },
      body: currentPhoto,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || '画像を読み込めません');

    boardDetected = data.detected;
    const preview = document.getElementById('preview');
    preview.src = data.preview;
    document.getElementById('previewWrap').style.display = 'block';
    board = Array.from({ length: 9 }, (_, row) => Array.from({ length: 9 }, (_, column) => {
      const cell = data.cells[row * 9 + column];
      return cell.piece || (cell.occupied ? '?' : null);
    }));
    boardDirty = true;
    renderBoard();

    const pending = board.flat().filter((piece) => piece === '?').length;
    const geometry = data.detected
      ? `盤の格子を見つけました（スコア ${data.grid_score}）。`
      : '盤の格子を十分に検出できませんでした。撮影し直してください。';
    recognitionEl.textContent = `${geometry} 要確認 ${pending} マス。`;
    recognitionEl.style.color = data.detected ? 'var(--accent)' : 'var(--red)';
    updateSubmitButton(pending);
  } catch (error) {
    currentPhoto = null;
    recognitionEl.textContent = `写真の読み込みに失敗しました: ${error.message}`;
    recognitionEl.style.color = 'var(--red)';
    updateSubmitButton();
  } finally {
    takePhotoBtn.disabled = false;
    takePhotoBtn.textContent = '写真を撮る';
  }
}

takePhotoBtn.onclick = () => {
  photoEl.value = '';
  photoEl.click();
};
photoEl.addEventListener('change', () => {
  const file = photoEl.files[0];
  if (file) void sendPhoto(file);
});

submitBoardBtn.onclick = async () => {
  if (!currentPhoto || submitBoardBtn.disabled) return;
  submittingBoard = true;
  updateSubmitButton();
  datasetStatusEl.style.display = 'block';
  datasetStatusEl.textContent = '写真と修正後の盤面をサーバへ送信しています…';
  datasetStatusEl.style.color = 'var(--accent)';
  const form = new FormData();
  form.append('image', currentPhoto, 'shogi-board.jpg');
  form.append('board', JSON.stringify(board));
  form.append('hands', JSON.stringify(hands));
  form.append('turn', turn);
  try {
    const response = await fetch('/api/dataset', { method: 'POST', body: form });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || 'データを保存できませんでした');
    const clipboardMessage = result.clipboard_copied
      ? 'SFENをPCのクリップボードにコピーしました。'
      : 'PCのクリップボードにはコピーできませんでした。';
    datasetStatusEl.textContent = `学習データを保存しました（全${result.saved_cells}マス）。${clipboardMessage}`;
    boardDirty = false;
    pollTrainingStatus();
  } catch (error) {
    datasetStatusEl.textContent = `送信エラー: ${error.message}`;
    datasetStatusEl.style.color = 'var(--red)';
  } finally {
    submittingBoard = false;
    updateSubmitButton();
  }
};

async function pollTrainingStatus() {
  try {
    const response = await fetch('/api/dataset/status');
    const status = await response.json();
    datasetStatusEl.style.display = 'block';
    if (status.state === 'training' || status.state === 'queued') {
      datasetStatusEl.textContent = status.message;
      setTimeout(pollTrainingStatus, 1800);
    } else if (status.state === 'ready' || status.state === 'collecting') {
      datasetStatusEl.textContent = status.message;
    } else if (status.state === 'error') {
      datasetStatusEl.textContent = status.message;
      datasetStatusEl.style.color = 'var(--red)';
    }
  } catch {
    datasetStatusEl.textContent = '学習状況を取得できませんでした。';
  }
}

fetch('/api/dataset/status').then((response) => response.json()).then((status) => {
  if (status.saved_positions || status.state !== 'ready') {
    datasetStatusEl.style.display = 'block';
    datasetStatusEl.textContent = status.message || '';
  }
}).catch(() => {});

renderBoard();
renderHands();
