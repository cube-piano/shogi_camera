// 画面要素と四隅・ラベルの選択状態を保持します。
const $ = (selector) => document.querySelector(selector);
const canvas = $('#photo');
const context = canvas.getContext('2d');

let currentFile = '';
let points = [];
let rectifiedDataUrl = '';
let selectedLabel = '';
let sourceWidth = 0;
let sourceHeight = 0;

const pieceNames = {
  king: '玉', rook: '飛', bishop: '角', gold: '金',
  silver: '銀', knight: '桂', lance: '香', pawn: '歩',
  promoted_rook: '龍', promoted_bishop: '馬',
  promoted_silver: '成銀', promoted_knight: '成桂',
  promoted_lance: '成香', promoted_pawn: 'と',
};

// ボタンに駒文字と所有者を表示し、押下時にラベル確認へ進めます。
document.querySelectorAll('[data-label]').forEach((button) => {
  const label = button.dataset.label;
  // 空マスも含め、すべてのボタンにラベル確認イベントを登録します。
  button.addEventListener('click', () => showLabelConfirmation(label));
  if (label === 'empty') {
    button.textContent = '空マス';
    return;
  }
  const [side, ...pieceParts] = label.split('_');
  button.textContent = `${pieceNames[pieceParts.join('_')]}\n${side === 'self' ? '自分' : '相手'}`;
});

// サーバから次の未処理写真を取得して、四隅選択画面に表示します。
async function loadNextPhoto() {
  const response = await fetch('/next');
  const data = await response.json();

  if (!data.name || data.name.startsWith('完了')) {
    $('#work').classList.add('hidden');
    $('#rectify-confirm').classList.add('hidden');
    $('#label-confirm').classList.add('hidden');
    $('#done').classList.remove('hidden');
    $('#progress').textContent = '完了';
    return;
  }

  currentFile = data.name;
  points = [];
  rectifiedDataUrl = '';
  $('#filename').textContent = currentFile;
  $('#progress').textContent = `${data.index} / ${data.total}`;
  $('#work').classList.remove('hidden');
  $('#rectify-confirm').classList.add('hidden');
  $('#label-confirm').classList.add('hidden');
  await drawSourcePhoto();
}

// 表示サイズに縮小した写真とキャンバスの座標を一致させます。
async function drawSourcePhoto() {
  const image = new Image();
  image.onload = () => {
    sourceWidth = image.naturalWidth;
    sourceHeight = image.naturalHeight;
    const scale = Math.min(1, 1100 / sourceWidth, 720 / sourceHeight);
    canvas.width = Math.round(sourceWidth * scale);
    canvas.height = Math.round(sourceHeight * scale);
    canvas.style.width = `${canvas.width}px`;
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
  };
  image.src = `/image?name=${encodeURIComponent(currentFile)}`;
}

// クリック位置をキャンバス座標に変換し、赤丸で示します。
canvas.addEventListener('click', async (event) => {
  if (points.length >= 4) return;

  const bounds = canvas.getBoundingClientRect();
  const x = Math.max(0, Math.min(canvas.width - 1,
    Math.round((event.clientX - bounds.left) * canvas.width / bounds.width)));
  const y = Math.max(0, Math.min(canvas.height - 1,
    Math.round((event.clientY - bounds.top) * canvas.height / bounds.height)));
  points.push([x, y]);

  // 半径を以前の設定の半分以下にし、写真サイズに応じて調整します。
  const markerRadius = Math.max(3, Math.min(4, canvas.width / 500));
  context.fillStyle = '#ff3434';
  context.beginPath();
  context.arc(x, y, markerRadius, 0, Math.PI * 2);
  context.fill();

  if (points.length === 4) {
    await rectifyAndShowConfirmation();
  }
});

// 四隅をサーバへ送り、補正した画像の確認画面を表示します。
async function rectifyAndShowConfirmation() {
  const response = await fetch('/rectify', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      points,
      canvas_width: canvas.width,
      canvas_height: canvas.height,
    }),
  });
  const data = await response.json();
  rectifiedDataUrl = `data:image/png;base64,${data.image}`;
  $('#rectified-image').src = rectifiedDataUrl;
  $('#work').classList.add('hidden');
  $('#rectify-confirm').classList.remove('hidden');
}

// 選んだラベルと整形画像を、保存前にもう一度確認できるようにします。
function showLabelConfirmation(label) {
  if (!rectifiedDataUrl) {
    alert('先に四隅を指定し、整形画像を確認してください。');
    return;
  }
  selectedLabel = label;
  const readableLabel = label === 'empty'
    ? '空マス'
    : label.replace('self_', '自分・').replace('opponent_', '相手・');
  $('#selected-label').textContent = `選択したラベル: ${readableLabel}`;
  $('#labeled-image').src = rectifiedDataUrl;
  $('#work').classList.add('hidden');
  $('#label-confirm').classList.remove('hidden');
}

// 四隅指定をやり直す場合は写真を再描画して、点をリセットします。
$('#redo').addEventListener('click', async () => {
  points = [];
  rectifiedDataUrl = '';
  await drawSourcePhoto();
});
$('#rectify-back').addEventListener('click', async () => {
  points = [];
  rectifiedDataUrl = '';
  $('#rectify-confirm').classList.add('hidden');
  $('#work').classList.remove('hidden');
  await drawSourcePhoto();
});

// 整形確認を通過すると、右側のラベルボタンを選べる画面へ戻ります。
$('#rectify-accept').addEventListener('click', () => {
  $('#rectify-confirm').classList.add('hidden');
  $('#work').classList.remove('hidden');
});
$('#label-back').addEventListener('click', () => {
  $('#label-confirm').classList.add('hidden');
  $('#work').classList.remove('hidden');
});

// 最終確認で確定した場合だけ保存し、次の写真を読み込みます。
$('#save').addEventListener('click', async () => {
  const response = await fetch('/label', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ label: selectedLabel }),
  });
  if (!response.ok) {
    alert('保存できませんでした。写真とラベルを確認してください。');
    return;
  }
  await loadNextPhoto();
});

// スキップ操作では画像をラベル付けせず、元写真だけ処理済みに移動します。
$('#skip').addEventListener('click', async () => {
  await fetch('/skip', { method: 'POST' });
  await loadNextPhoto();
});

loadNextPhoto();
