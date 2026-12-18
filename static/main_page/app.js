// HTML要素を一度だけ取得して、画面操作から使います。
const $ = (selector) => document.querySelector(selector);
const boardElement = $('#board');
const photoInput = $('#photo');
const photoButton = $('#takePhoto');
const preview = $('#preview');
const previewWrap = $('#previewWrap');
const recognitionMessage = $('#recognition');
const datasetMessage = $('#datasetStatus');
const submitButton = $('#submitBoard');
const sfenOutput = $('#sfen');
const pickerBackdrop = $('#pickerBackdrop');
const pickerContent = $('#pickerContent');

// SFENの駒記号に対応する表示名です。
const pieceNames = {
    K: '玉', R: '飛', B: '角', G: '金', S: '銀', N: '桂', L: '香', P: '歩',
    '+R': '龍', '+B': '馬', '+S': '全', '+N': '圭', '+L': '杏', '+P': 'と',
};
const handTypes = ['R', 'B', 'G', 'S', 'N', 'L', 'P'];
const boardTypes = ['K', ...handTypes, '+R', '+B', '+S', '+N', '+L', '+P'];

// boardは先手側から見た9行×9列、handsのb/wは先手/後手です。
let board = emptyBoard();
let hands = { b: {}, w: {} };
let turn = 'b';
let currentPhoto = null;
let boardDetected = false;
let boardEdited = false;
let submitting = false;
let pickerTarget = null;

function emptyBoard() {
    return Array.from({ length: 9 }, () => Array(9).fill(null));
}

function sideName(side) {
    return side === 'b' ? '下側' : '上側';
}

function pieceName(piece) {
    return pieceNames[piece.toUpperCase()] || '？';
}

// 盤面の81マスを作り、クリックしたマスの駒選択を開きます。
function renderBoard() {
    boardElement.replaceChildren();
    board.forEach((rank, row) => rank.forEach((piece, column) => {
        const square = document.createElement('button');
        square.type = 'button';
        square.className = `square${piece ? '' : ' empty'}${piece === '?' ? ' uncertain' : ''}`;
        square.setAttribute('aria-label', `${row + 1}段 ${9 - column}筋 ${piece ? pieceName(piece) : '空き'}`);

        if (!piece) {
            square.textContent = '·';
        } else if (piece !== '?') {
            if (piece.startsWith('+')) {
                const promotion = document.createElement('span');
                promotion.className = 'promoted';
                promotion.textContent = '+';
                square.append(promotion);
            }
            const text = document.createElement('span');
            text.className = 'piece';
            text.textContent = pieceName(piece);
            square.append(text);
            // 後手の駒は盤上で上下を反転して表示します。
            if (piece === piece.toLowerCase()) square.style.transform = 'rotate(180deg)';
        } else {
            square.textContent = '?';
        }

        square.addEventListener('click', () => openPicker({ type: 'board', row, column }));
        boardElement.append(square);
    }));
    updateSfen();
}

// 持ち駒を上下それぞれの欄へ描画します。下側は先手、上側は後手です。
function renderHands() {
    renderHandSide('w', $('#hands-top'));
    renderHandSide('b', $('#hands-bottom'));
}

function renderHandSide(side, container) {
    //   container.replaceChildren();
    const box = document.createElement('section');
    box.className = 'hand';

    const title = document.createElement('div');
    title.className = 'hand-title';
    title.textContent = `${side === 'b' ? '☗' : '☖'} ${sideName(side)}の持ち駒`;
    box.append(title);

    const row = document.createElement('div');
    row.className = 'hand-row';
    handTypes.forEach((type) => {
        const count = hands[side][type] || 0;
        if (!count) return;

        const item = document.createElement('div');
        item.className = 'hand-piece';
        const name = document.createElement('span');
        name.textContent = pieceNames[type];
        const amount = document.createElement('span');
        amount.className = 'count';
        amount.textContent = String(count);
        const add = handCountButton('+', `${pieceNames[type]}を増やす`, () => changeHand(side, type, 1));
        const remove = handCountButton('−', `${pieceNames[type]}を減らす`, () => changeHand(side, type, -1));
        item.append(name, amount, add, remove);
        row.append(item);
    });
    box.append(row);

    const addPiece = document.createElement('button');
    addPiece.type = 'button';
    addPiece.className = 'hand-add';
    addPiece.textContent = '＋ 持ち駒を追加';
    addPiece.addEventListener('click', () => openPicker({ type: 'hand', side }));
    box.append(addPiece);
    container.append(box);
}

function handCountButton(text, label, action) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = text;
    button.setAttribute('aria-label', label);
    button.addEventListener('click', action);
    return button;
}

function changeHand(side, type, delta) {
    const count = (hands[side][type] || 0) + delta;
    if (count > 0) hands[side][type] = count;
    else delete hands[side][type];
    markBoardEdited();
    renderHands();
}

// SFENを更新し、未確定マスや写真の状態に応じて送信ボタンを制御します。
function updateSfen() {
    const unknownCount = board.flat().filter((piece) => piece === '?').length;
    if (unknownCount) {
        sfenOutput.textContent = `未確定のマスが${unknownCount}個あります。盤面を確認してください。`;
        updateSubmitButton(unknownCount);
        return;
    }

    const ranks = board.map((rank) => {
        let output = '';
        let emptyCount = 0;
        rank.forEach((piece) => {
            if (!piece) {
                emptyCount += 1;
                return;
            }
            if (emptyCount) output += String(emptyCount);
            emptyCount = 0;
            output += piece;
        });
        if (emptyCount) output += String(emptyCount);
        return output;
    }).join('/');

    let handText = '';
    ['b', 'w'].forEach((side) => handTypes.forEach((type) => {
        const count = hands[side][type] || 0;
        if (count) handText += `${count > 1 ? count : ''}${side === 'b' ? type : type.toLowerCase()}`;
    }));
    sfenOutput.textContent = `sfen ${ranks} ${turn} ${handText || '-'} 1`;
    updateSubmitButton(0);
}

function updateSubmitButton(unknownCount = board.flat().filter((piece) => piece === '?').length) {
    submitButton.disabled = !currentPhoto || !boardDetected || !boardEdited || unknownCount > 0 || submitting;
}

function markBoardEdited() {
    boardEdited = true;
    updateSfen();
}

// 盤上用または持ち駒用の駒選択ボタンを必要な種類だけ作ります。
function openPicker(target) {
    pickerTarget = target;
    pickerContent.replaceChildren();
    $('#pickerTitle').textContent = target.type === 'hand'
        ? `${sideName(target.side)}の持ち駒を追加`
        : '駒を選択';

    if (target.type === 'board') {
        const empty = document.createElement('button');
        empty.type = 'button';
        empty.className = 'pick empty-pick';
        empty.textContent = '空きにする';
        empty.addEventListener('click', () => selectPiece(null));
        pickerContent.append(empty);
    }

    const sides = target.type === 'hand' ? [target.side] : ['b', 'w'];
    sides.forEach((side) => {
        const group = document.createElement('section');
        group.className = 'picker-group';
        const heading = document.createElement('div');
        heading.className = 'picker-label';
        heading.textContent = `${side === 'b' ? '☗' : '☖'} ${sideName(side)}の駒`;
        const choices = document.createElement('div');
        choices.className = 'picker-grid';
        (target.type === 'hand' ? handTypes : boardTypes).forEach((type) => {
            const piece = side === 'b' ? type : type.toLowerCase();
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'pick';
            button.textContent = `${pieceName(type)} ${type}`;
            button.addEventListener('click', () => selectPiece(piece));
            choices.append(button);
        });
        group.append(heading, choices);
        pickerContent.append(group);
    });
    pickerBackdrop.classList.add('open');
}

// 選択した駒を盤面か持ち駒へ反映します。
function selectPiece(piece) {
    if (pickerTarget.type === 'board') {
        board[pickerTarget.row][pickerTarget.column] = piece;
        markBoardEdited();
    } else if (piece) {
        const type = piece.replace('+', '').toUpperCase();
        hands[pickerTarget.side][type] = (hands[pickerTarget.side][type] || 0) + 1;
        markBoardEdited();
    }
    pickerBackdrop.classList.remove('open');
    renderBoard();
    renderHands();
}

// 手番と選択ダイアログの操作を登録します。
$('#closePicker').addEventListener('click', () => pickerBackdrop.classList.remove('open'));
pickerBackdrop.addEventListener('click', (event) => {
    if (event.target === pickerBackdrop) pickerBackdrop.classList.remove('open');
});
$('#turnB').addEventListener('click', () => setTurn('b'));
$('#turnW').addEventListener('click', () => setTurn('w'));

function setTurn(side) {
    turn = side;
    markBoardEdited();
    $('#turnB').classList.toggle('active', side === 'b');
    $('#turnW').classList.toggle('active', side === 'w');
}

// スマートフォンの画像向きを適用し、転送しやすいJPEGへ縮小します。
async function preparePhoto(file) {
    let image;
    if (window.createImageBitmap) {
        try {
            image = await createImageBitmap(file, { imageOrientation: 'from-image' });
        } catch {
            image = null;
        }
    }
    if (!image) {
        image = await new Promise((resolve, reject) => {
            const element = new Image();
            const url = URL.createObjectURL(file);
            element.onload = () => {
                URL.revokeObjectURL(url);
                resolve(element);
            };
            element.onerror = reject;
            element.src = url;
        });
    }

    const scale = Math.min(1, 2400 / Math.max(image.width, image.height));
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(image.width * scale);
    canvas.height = Math.round(image.height * scale);
    canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
    if (typeof image.close === 'function') image.close();
    return new Promise((resolve, reject) => {
        canvas.toBlob((blob) => blob ? resolve(blob) : reject(new Error('写真を変換できませんでした')), 'image/jpeg', 0.9);
    });
}

// 写真を推論APIへ送り、認識結果を盤面とプレビューへ表示します。
async function recognizePhoto(file) {
    photoButton.disabled = true;
    photoButton.textContent = '写真を読み込んでいます…';
    recognitionMessage.style.display = 'block';
    recognitionMessage.style.color = 'var(--accent)';
    recognitionMessage.textContent = '写真をPCへ送信して盤面を認識しています。';
    datasetMessage.style.display = 'none';
    currentPhoto = null;
    boardDetected = false;
    boardEdited = false;
    updateSubmitButton();

    try {
        currentPhoto = await preparePhoto(file);
        const response = await fetch('/api/recognize', {
            method: 'POST',
            headers: { 'Content-Type': 'image/jpeg' },
            body: currentPhoto,
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.detail || '盤面を認識できませんでした');

        boardDetected = result.detected;
        preview.src = result.preview;
        previewWrap.style.display = 'block';
        board = Array.from({ length: 9 }, (_, row) => Array.from({ length: 9 }, (_, column) => {
            const cell = result.cells[row * 9 + column];
            return cell.piece || (cell.occupied ? '?' : null);
        }));
        boardEdited = false;
        renderBoard();

        const unknownCount = board.flat().filter((piece) => piece === '?').length;
        const detectedText = result.detected
            ? `盤面を検出しました（スコア ${result.grid_score}）。`
            : '盤面の四隅を検出できませんでした。';
        recognitionMessage.textContent = `${detectedText} 要確認 ${unknownCount}マス。`;
        recognitionMessage.style.color = result.detected ? 'var(--accent)' : 'var(--red)';
        updateSubmitButton(unknownCount);
    } catch (error) {
        currentPhoto = null;
        recognitionMessage.textContent = `認識エラー: ${error.message}`;
        recognitionMessage.style.color = 'var(--red)';
    } finally {
        photoButton.disabled = false;
        photoButton.textContent = '写真を撮る';
    }
}

// 写真選択とアップロードを開始します。
photoButton.addEventListener('click', () => {
    photoInput.value = '';
    photoInput.click();
});
photoInput.addEventListener('change', () => {
    const [file] = photoInput.files;
    if (file) void recognizePhoto(file);
});

// 編集後の写真と正解盤面を保存し、SFENはサーバ側でクリップボードへ送ります。
submitButton.addEventListener('click', async () => {
    if (submitButton.disabled || !currentPhoto) return;
    submitting = true;
    submitButton.textContent = '送信しています…';
    updateSubmitButton();
    datasetMessage.style.display = 'block';
    datasetMessage.style.color = 'var(--accent)';
    datasetMessage.textContent = '写真と盤面をPCへ保存しています。';

    const form = new FormData();
    form.append('image', currentPhoto, 'shogi-board.jpg');
    form.append('board', JSON.stringify(board));
    form.append('hands', JSON.stringify(hands));
    form.append('turn', turn);
    try {
        const response = await fetch('/api/dataset', { method: 'POST', body: form });
        const result = await response.json();
        if (!response.ok) throw new Error(result.detail || '保存できませんでした');
        const copied = result.clipboard_copied
            ? 'SFENをPCのクリップボードにコピーしました。'
            : 'PCのクリップボードへコピーできませんでした。';
        datasetMessage.textContent = `写真と盤面を保存しました（${result.saved_cells}マス）。${copied}`;
        boardEdited = false;
    } catch (error) {
        datasetMessage.textContent = `送信エラー: ${error.message}`;
        datasetMessage.style.color = 'var(--red)';
    } finally {
        submitting = false;
        submitButton.textContent = '盤面を送信';
        updateSubmitButton();
    }
});

// 初期画面に空の盤面と持ち駒欄を描きます。
renderBoard();
renderHands();
