// SFENの駒記号と画面に表示する名前です。
const PIECE_NAMES = {
    K: '玉', R: '飛', B: '角', G: '金', S: '銀', N: '桂', L: '香', P: '歩',
    '+R': '龍', '+B': '馬', '+S': '全', '+N': '圭', '+L': '杏', '+P': 'と',
};
const HAND_TYPES = ['R', 'B', 'G', 'S', 'N', 'L', 'P'];
const BOARD_TYPES = ['K', ...HAND_TYPES, '+R', '+B', '+S', '+N', '+L', '+P'];

/** 指定したタグを作り、必要なクラスと表示文字を設定します。 */
function createElement(tag, className = '', text = '') {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text) element.textContent = text;
    return element;
}

/** 先手と後手を画面上の位置に対応させます。 */
function sideName(side) {
    return side === 'b' ? '下側' : '上側';
}

/** 大文字と小文字の駒記号を共通の表示名に変換します。 */
function pieceName(piece) {
    return PIECE_NAMES[piece.toUpperCase()] || '？';
}

/** JSONを送受信し、サーバが返したエラーを呼び出し元へ伝えます。 */
async function requestJson(url, options) {
    const response = await fetch(url, options);
    let result;
    // JSON以外の応答も、画面に表示できるエラーへ変換します。
    try {
        result = await response.json();
    } catch {
        throw new Error('サーバからの応答を読み取れませんでした。');
    }
    if (!response.ok) {
        // FastAPIの詳細メッセージが文字列なら、その内容を表示します。
        const message = typeof result.detail === 'string' ? result.detail : '処理に失敗しました。';
        throw new Error(message);
    }
    return result;
}

/** 盤面、持ち駒、手番を保持し、SFENへの変換を担当します。 */
class ShogiPosition {
    /** 空の盤面と持ち駒で局面を初期化します。 */
    constructor() {
        this.reset();
    }

    /** 新しい写真を読み込むときに、前の局面を消します。 */
    reset() {
        this.board = Array.from({ length: 9 }, () => Array(9).fill(null));
        this.hands = { b: {}, w: {} };
        this.turn = 'b';
    }

    /** 認識結果を9行×9列に並べ、判定できなかった駒を「?」にします。 */
    loadRecognition(cells) {
        if (!Array.isArray(cells) || cells.length !== 81) {
            throw new Error('盤面の認識結果が正しくありません。');
        }

        this.board = Array.from({ length: 9 }, (_, row) =>
            Array.from({ length: 9 }, (_, column) => {
                const cell = cells[row * 9 + column];
                // 空きマスと、駒はあるものの種類が不明なマスを区別します。
                return cell.piece || (cell.occupied ? '?' : null);
            })
        );
    }

    /** 指定したマスの駒を変更します。nullを渡すと空きマスになります。 */
    setSquare(row, column, piece) {
        if (this.board[row][column] === piece) return false;
        this.board[row][column] = piece;
        return true;
    }

    /** 持ち駒の枚数を増減し、0枚になった種類を取り除きます。 */
    changeHand(side, type, delta) {
        const count = (this.hands[side][type] || 0) + delta;
        if (count > 0) {
            this.hands[side][type] = count;
        } else {
            delete this.hands[side][type];
        }
    }

    /** 手番を先手または後手に切り替えます。 */
    setTurn(side) {
        this.turn = side;
    }

    /** 種類が未確定のマスを数えます。 */
    get unknownCount() {
        return this.board.flat().filter((piece) => piece === '?').length;
    }

    /** サーバへ送信する局面データをまとめます。 */
    get payload() {
        return { board: this.board, hands: this.hands, turn: this.turn };
    }

    /** 未確定マスを空きとして扱い、盤面と持ち駒をSFENに変換します。 */
    toSfen() {
        const ranks = this.board.map((rank) => {
            let text = '';
            let empty = 0;
            for (const piece of rank) {
                if (!piece || piece === '?') {
                    empty += 1;
                    continue;
                }
                // 駒の直前で連続した空きマスを出力します。
                if (empty) text += String(empty);
                empty = 0;
                text += piece;
            }
            if (empty) text += String(empty);
            return text;
        }).join('/');

        let handText = '';
        for (const side of ['b', 'w']) {
            for (const type of HAND_TYPES) {
                const count = this.hands[side][type] || 0;
                if (!count) continue;
                const piece = side === 'b' ? type : type.toLowerCase();
                handText += (count > 1 ? String(count) : '') + piece;
            }
        }
        return `sfen ${ranks} ${this.turn} ${handText || '-'} 1`;
    }
}

/** 盤面と持ち駒の表示、駒選択ダイアログを管理します。 */
class BoardEditor {
    /** 編集対象と変更通知を受け取り、固定の画面操作を登録します。 */
    constructor(position, onChange) {
        this.position = position;
        this.onChange = onChange;
        this.board = document.getElementById('board');
        this.backdrop = document.getElementById('pickerBackdrop');
        this.pickerTitle = document.getElementById('pickerTitle');
        this.pickerContent = document.getElementById('pickerContent');
        this.target = null;

        // 手番ボタンとダイアログの閉じ方を一度だけ登録します。
        document.getElementById('turnB').addEventListener('click', () => this.setTurn('b'));
        document.getElementById('turnW').addEventListener('click', () => this.setTurn('w'));
        document.getElementById('closePicker').addEventListener('click', () => this.closePicker());
        this.backdrop.addEventListener('click', (event) => {
            if (event.target === this.backdrop) this.closePicker();
        });
        document.addEventListener('keydown', (event) => {
            if (event.key === 'Escape' && this.target) this.closePicker();
        });
    }

    /** 局面データから盤面、持ち駒、手番、SFENを描き直します。 */
    render() {
        this.renderBoard();
        this.renderHands();
        this.renderTurn();
        // 未確定マスは盤上で強調し、SFENでは空きとして表示します。
        const count = this.position.unknownCount;
        document.getElementById('sfen').textContent = this.position.toSfen();
        document.getElementById('uncertainNote').hidden = count === 0;
    }

    /** 81マスを描画し、各マスから駒を選べるようにします。 */
    renderBoard() {
        this.board.replaceChildren();
        this.position.board.forEach((rank, row) => rank.forEach((piece, column) => {
            const square = createElement('button', 'square');
            square.type = 'button';
            square.classList.toggle('empty', !piece);
            square.classList.toggle('uncertain', piece === '?');
            square.setAttribute('aria-label',
                `${row + 1}段 ${9 - column}筋 ${piece ? pieceName(piece) : '空き'}`);

            if (!piece || piece === '?') {
                square.textContent = piece ? '?' : '·';
            } else {
                // 後手の駒は180度回転させます。
                square.append(createElement('span', 'piece', pieceName(piece)));
                square.classList.toggle('reverse', piece === piece.toLowerCase());
            }

            square.addEventListener('click', () => this.openPicker({ type: 'board', row, column }));
            this.board.append(square);
        }));
    }

    /** 上下の持ち駒欄をそれぞれ描画します。 */
    renderHands() {
        this.renderHandSide('w', document.getElementById('hands-top'));
        this.renderHandSide('b', document.getElementById('hands-bottom'));
    }

    /** 一方の持ち駒と、枚数を増減するボタンを作ります。 */
    renderHandSide(side, container) {
        const box = createElement('section', 'hand');
        const title = createElement('div', 'section-label muted-text',
            `${side === 'b' ? '☗' : '☖'} ${sideName(side)}の持ち駒`);
        const row = createElement('div', 'hand-row');
        box.append(title, row);

        for (const type of HAND_TYPES) {
            const count = this.position.hands[side][type] || 0;
            if (!count) continue;

            const item = createElement('div', 'hand-piece');
            item.append(
                createElement('span', '', pieceName(type)),
                createElement('span', 'count', String(count)),
                this.handButton('+', `${pieceName(type)}を増やす`, side, type, 1),
                this.handButton('−', `${pieceName(type)}を減らす`, side, type, -1)
            );
            row.append(item);
        }

        // 持ち駒がない場合も、ここから種類を選んで追加できます。
        const add = createElement('button', 'hand-add muted-text', '＋ 持ち駒を追加');
        add.type = 'button';
        add.addEventListener('click', () => this.openPicker({ type: 'hand', side }));
        box.append(add);
        container.replaceChildren(box);
    }

    /** 持ち駒の枚数を指定量だけ増減するボタンを作ります。 */
    handButton(text, label, side, type, delta) {
        const button = createElement('button', '', text);
        button.type = 'button';
        button.setAttribute('aria-label', label);
        button.addEventListener('click', () => {
            // データを更新してから画面全体へ変更を通知します。
            this.position.changeHand(side, type, delta);
            this.onChange();
        });
        return button;
    }

    /** 現在の手番に合わせて選択状態を表示します。 */
    renderTurn() {
        for (const side of ['b', 'w']) {
            const button = document.getElementById(side === 'b' ? 'turnB' : 'turnW');
            const active = this.position.turn === side;
            button.classList.toggle('active', active);
            button.setAttribute('aria-pressed', String(active));
        }
    }

    /** 手番が変わったときに局面へ反映し、画面へ通知します。 */
    setTurn(side) {
        // 同じ手番を押した場合は編集済みにしません。
        if (this.position.turn === side) return;
        this.position.setTurn(side);
        this.onChange();
    }

    /** 編集対象に応じて、空きマスや駒の選択肢を表示します。 */
    openPicker(target) {
        this.target = target;
        this.pickerContent.replaceChildren();
        this.pickerTitle.textContent = target.type === 'hand'
            ? `${sideName(target.side)}の持ち駒を追加`
            : '駒を選択';

        // 盤上のマスだけ空きマスへの変更を許可します。
        if (target.type === 'board') {
            const empty = createElement('button', 'pick empty-pick', '空きにする');
            empty.type = 'button';
            empty.addEventListener('click', () => this.selectPiece(null));
            this.pickerContent.append(empty);
        }

        // 盤面と同じく、上側の駒を先に表示します。
        const sides = target.type === 'hand' ? [target.side] : ['w', 'b'];
        const types = target.type === 'hand' ? HAND_TYPES : BOARD_TYPES;
        for (const side of sides) {
            // 先後それぞれの選択肢をグループにまとめます。
            const group = createElement('section', 'picker-group');
            const label = createElement('div', 'section-label muted-text',
                `${side === 'b' ? '☗' : '☖'} ${sideName(side)}の駒`);
            const grid = createElement('div', 'picker-grid');
            for (const type of types) {
                const piece = side === 'b' ? type : type.toLowerCase();
                const button = createElement('button', 'pick', pieceName(type));
                button.type = 'button';
                button.addEventListener('click', () => this.selectPiece(piece));
                grid.append(button);
            }
            group.append(label, grid);
            this.pickerContent.append(group);
        }
        this.backdrop.classList.add('open');
        document.getElementById('closePicker').focus();
    }

    /** 選んだ駒を盤上または持ち駒へ反映します。 */
    selectPiece(piece) {
        if (!this.target) return;
        let changed = false;
        if (this.target.type === 'board') {
            changed = this.position.setSquare(this.target.row, this.target.column, piece);
        } else if (piece) {
            // 持ち駒は先後にかかわらず大文字の基本駒記号で保持します。
            this.position.changeHand(this.target.side, piece.toUpperCase(), 1);
            changed = true;
        }
        this.closePicker();
        if (changed) this.onChange();
    }

    /** 選択ダイアログを閉じ、編集対象を解除します。 */
    closePicker() {
        this.backdrop.classList.remove('open');
        // 閉じた後のキー操作で古い編集対象を使わないようにします。
        this.target = null;
    }
}

/** 写真の読み込み、縮小、盤面認識APIへの送信を担当します。 */
class PhotoRecognizer {
    /** 画像の向きを反映し、ブラウザで描画できる画像を読み込みます。 */
    async readImage(file) {
        if (window.createImageBitmap) {
            try {
                return await window.createImageBitmap(file, { imageOrientation: 'from-image' });
            } catch {
                // 対応していない形式ではImage要素による読み込みを試します。
            }
        }
        return new Promise((resolve, reject) => {
            const image = new Image();
            const url = URL.createObjectURL(file);
            image.onload = () => {
                URL.revokeObjectURL(url);
                resolve(image);
            };
            image.onerror = () => {
                URL.revokeObjectURL(url);
                reject(new Error('写真を読み込めませんでした。'));
            };
            image.src = url;
        });
    }

    /** 転送サイズを抑えるため、長辺を最大2400ピクセルにしてJPEGへ変換します。 */
    async prepare(file) {
        const image = await this.readImage(file);
        const scale = Math.min(1, 2400 / Math.max(image.width, image.height));
        const canvas = document.createElement('canvas');
        canvas.width = Math.round(image.width * scale);
        canvas.height = Math.round(image.height * scale);
        const context = canvas.getContext('2d');
        if (!context) throw new Error('写真の変換を開始できませんでした。');
        context.drawImage(image, 0, 0, canvas.width, canvas.height);
        if (typeof image.close === 'function') image.close();

        return new Promise((resolve, reject) => {
            canvas.toBlob((blob) => {
                if (blob) resolve(blob);
                else reject(new Error('写真をJPEGに変換できませんでした。'));
            }, 'image/jpeg', 0.9);
        });
    }

    /** 自動検出、または指定された四隅による補正と駒認識を依頼します。 */
    async recognize(photo, corners = null) {
        const path = corners ? '/api/recognize/manual' : '/api/recognize';
        const query = corners ? '?' + new URLSearchParams({ corners: JSON.stringify(corners) }) : '';
        return requestJson(path + query, {
            method: 'POST',
            headers: { 'Content-Type': 'image/jpeg' },
            body: photo,
        });
    }
}

/** 元写真上で左上から時計回りに四隅を指定する画面を管理します。 */
class CornerEditor {
    /** 四隅の選択、やり直し、確定の操作を登録します。 */
    constructor(recognizer, onConfirm) {
        this.recognizer = recognizer;
        this.onConfirm = onConfirm;
        this.container = document.getElementById('cornerEditor');
        this.actions = document.getElementById('cornerActions');
        this.canvas = document.getElementById('cornerCanvas');
        this.hint = document.getElementById('cornerHint');
        this.confirm = document.getElementById('confirmCorners');
        this.resetButton = document.getElementById('resetCorners');
        this.cancelButton = document.getElementById('cancelCorners');
        this.image = null;
        this.points = [];
        this.busy = false;

        this.canvas.addEventListener('click', (event) => this.addPoint(event));
        this.resetButton.addEventListener('click', () => this.reset());
        this.cancelButton.addEventListener('click', () => this.close());
        this.confirm.addEventListener('click', () => {
            if (!this.busy && this.points.length === 4) {
                void this.onConfirm(this.points.map((point) => [...point]));
            }
        });
    }

    /** 認識に使用した元写真を表示します。 */
    async open(photo) {
        const image = await this.recognizer.readImage(photo);
        this.close();
        this.image = image;
        this.canvas.width = image.width;
        this.canvas.height = image.height;
        this.actions.hidden = true;
        this.container.hidden = false;
        this.reset();
    }

    /** 表示サイズに左右されないよう、クリック位置を0〜1の座標で記録します。 */
    addPoint(event) {
        if (!this.image || this.busy || this.points.length >= 4) return;
        const rect = this.canvas.getBoundingClientRect();
        if (!rect.width || !rect.height) return;
        const x = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
        const y = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
        this.points.push([x, y]);
        this.draw();
        this.updateHint();
    }

    /** 元写真と指定済みの点を重ねて描きます。 */
    draw() {
        const context = this.canvas.getContext('2d');
        if (!context || !this.image) return;
        const { width, height } = this.canvas;
        context.drawImage(this.image, 0, 0, width, height);
        const radius = Math.max(2, width * 0.006);
        this.points.forEach(([x, y], index) => {
            const px = x * (width - 1);
            const py = y * (height - 1);
            context.beginPath();
            context.arc(px, py, radius, 0, Math.PI * 2);
            context.fillStyle = '#f33';
            context.fill();
            context.fillStyle = '#fff';
            context.font = 'bold ' + Math.max(14, width * 0.018) + 'px sans-serif';
            context.fillText(String(index + 1), px + radius, py - radius);
        });
    }

    /** 次に選ぶ角と確定できる状態を表示します。 */
    updateHint() {
        const names = ['左上', '右上', '右下', '左下'];
        this.hint.classList.remove('is-error');
        this.hint.textContent = this.points.length === 4
            ? '四隅を確認して「確定」を押してください。'
            : '左上から時計回りに指定します。次は「' + names[this.points.length] + '」です。';
        this.confirm.disabled = this.busy || this.points.length !== 4;
    }

    /** 指定した点をすべて消し、左上から選び直せるようにします。 */
    reset() {
        this.points = [];
        this.draw();
        this.updateHint();
    }

    /** 補正中の二重操作を防ぎます。 */
    setBusy(busy) {
        this.busy = busy;
        this.resetButton.disabled = busy;
        this.cancelButton.disabled = busy;
        this.confirm.disabled = busy || this.points.length !== 4;
    }

    /** 四隅の指定に失敗した理由を画面に表示します。 */
    showError(message) {
        this.hint.textContent = message + ' リセットして選び直してください。';
        this.hint.classList.add('is-error');
    }

    /** 元写真を解放し、通常の補正結果表示へ戻ります。 */
    close() {
        if (this.image && typeof this.image.close === 'function') this.image.close();
        this.image = null;
        this.points = [];
        this.container.hidden = true;
        this.actions.hidden = false;
    }
}

/** 端末のクリップボードへのコピーと、失敗時の再試行を担当します。 */
class ClipboardCopier {
    /** 操作中に書き込みを開始し、サーバからのSFENを後で渡せるようにします。 */
    begin() {
        if (!window.isSecureContext || !navigator.clipboard?.write || typeof ClipboardItem === 'undefined') {
            return null;
        }
        let resolve;
        let reject;
        const data = new Promise((res, rej) => {
            resolve = res;
            reject = rej;
        });
        // 写真の認識に失敗した場合、待機中の書き込みも中止します。
        void data.catch(() => {});
        try {
            const item = new ClipboardItem({ 'text/plain': data });
            const completed = navigator.clipboard.write([item]).then(() => true, () => false);
            return { resolve, reject, completed };
        } catch {
            reject(new Error('コピーを開始できませんでした。'));
            return null;
        }
    }

    /** サーバのSFENを渡してコピーを完了し、必要なら通常のコピーも試します。 */
    async finish(session, text) {
        if (session) {
            session.resolve(new Blob([text], { type: 'text/plain' }));
            if (await session.completed) return true;
        }
        return this.copy(text);
    }

    /** コピー待機中の処理を中止します。 */
    cancel(session) {
        if (session) session.reject(new Error('コピーを中止しました。'));
    }

    /** ブラウザのコピー機能を使い、失敗した場合は選択コピーを試します。 */
    async copy(text) {
        if (navigator.clipboard?.writeText) {
            try {
                await navigator.clipboard.writeText(text);
                return true;
            } catch {
                // ブラウザが非同期コピーを許可しない場合に備えます。
            }
        }
        const field = document.createElement('textarea');
        const focused = document.activeElement;
        field.value = text;
        field.setAttribute('readonly', '');
        field.style.position = 'fixed';
        field.style.left = '-9999px';
        document.body.append(field);
        try {
            field.focus();
            field.select();
            field.setSelectionRange(0, text.length);
            return document.execCommand('copy');
        } catch {
            return false;
        } finally {
            field.remove();
            if (focused instanceof HTMLElement) focused.focus({ preventScroll: true });
        }
    }
}

/** 写真認識、局面編集、SFENの送信とコピーの流れを管理します。 */
class PositionPage {
    /** 各機能を組み合わせ、写真選択と送信の操作を登録します。 */
    constructor() {
        this.position = new ShogiPosition();
        this.recognizer = new PhotoRecognizer();
        this.clipboard = new ClipboardCopier();
        this.editor = new BoardEditor(this.position, () => this.positionChanged());
        this.corners = new CornerEditor(this.recognizer, (points) => this.recognizeManual(points));
        this.photo = null;
        this.lastCopy = null;
        this.copyTimer = null;
        this.detected = false;
        this.edited = false;
        this.recognizing = false;
        this.submitting = false;
        this.openingCorners = false;
        this.photoInput = document.getElementById('photo');
        this.photoButton = document.getElementById('takePhoto');
        this.submitButton = document.getElementById('submitBoard');

        this.photoButton.addEventListener('click', () => {
            // 同じ写真も選び直せるようにします。
            this.photoInput.value = '';
            this.photoInput.click();
        });
        this.photoInput.addEventListener('change', () => {
            const [file] = this.photoInput.files;
            if (file && !this.isBusy) {
                const session = this.clipboard.begin();
                void this.recognize(file, session);
            }
        });
        document.getElementById('editCorners').addEventListener('click', () => void this.openCorners());
        this.submitButton.addEventListener('click', () => void this.submit());
        document.getElementById('copyFallback').addEventListener('click', () => void this.retryCopy());
        document.getElementById('dismissCopy').addEventListener('click', () => this.clearCopyStatus());

        this.editor.render();
        this.updateControls();
    }

    /** 認識や送信の途中で重複操作が起きないようにします。 */
    get isBusy() {
        return this.recognizing || this.submitting || this.openingCorners;
    }

    /** 実際に局面が変更されたときだけ送信ボタンを表示します。 */
    positionChanged() {
        this.edited = true;
        this.clearCopyStatus();
        this.editor.render();
        this.updateControls();
    }

    /** 処理状態と編集状態からボタンの表示を更新します。 */
    updateControls() {
        this.photoButton.disabled = this.isBusy;
        this.photoButton.textContent = this.recognizing ? '盤面を認識しています…' : '写真を撮る';
        document.getElementById('editCorners').disabled = this.isBusy;
        document.getElementById('positionPanel').inert = this.isBusy;
        document.getElementById('changeActions').hidden = !this.detected || !this.edited || this.isBusy;
    }

    /** 写真認識の状況を画面に表示します。 */
    showRecognition(message, isError = false) {
        const status = document.getElementById('recognition');
        status.textContent = message;
        status.classList.toggle('is-error', isError);
        status.hidden = false;
    }

    /** 古い局面のコピー結果を隠します。 */
    clearCopyStatus() {
        if (this.copyTimer !== null) {
            clearTimeout(this.copyTimer);
            this.copyTimer = null;
        }
        this.lastCopy = null;
        document.getElementById('copyStatus').hidden = true;
    }

    /** PCと端末それぞれのコピー結果を表示します。 */
    showCopyStatus(sfen, hostCopied, deviceCopied) {
        // 前回の通知タイマーが新しい通知を消さないようにします。
        this.clearCopyStatus();
        this.lastCopy = { sfen, hostCopied };
        const status = document.getElementById('copyStatus');
        const host = hostCopied ? 'PCにコピーしました。' : 'PCへのコピーに失敗しました。';
        const device = deviceCopied ? 'この端末にコピーしました。' : 'この端末への自動コピーに失敗しました。';
        document.getElementById('copyMessage').textContent = host + ' ' + device;
        document.getElementById('copyFallback').hidden = deviceCopied;
        status.classList.toggle('is-error', !hostCopied || !deviceCopied);
        status.hidden = false;
        if (hostCopied) {
            this.copyTimer = setTimeout(() => {
                this.copyTimer = null;
                if (deviceCopied) {
                    this.clearCopyStatus();
                } else {
                    // 端末のコピーに失敗した場合は再試行ボタンを残します。
                    document.getElementById('copyMessage').textContent = 'この端末への自動コピーに失敗しました。';
                }
            }, 5000);
        }
    }

    /** 自動コピーできなかった場合、利用者の操作で端末へのコピーを再試行します。 */
    async retryCopy() {
        if (!this.lastCopy) return;
        const { sfen, hostCopied } = this.lastCopy;
        const copied = await this.clipboard.copy(sfen);
        this.showCopyStatus(sfen, hostCopied, copied);
    }

    /** 現在の局面からサーバでSFENを生成し、PCと端末へコピーします。 */
    async publish(session) {
        try {
            const result = await requestJson('/api/position', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(this.position.payload),
            });
            const copied = await this.clipboard.finish(session, result.sfen);
            this.showCopyStatus(result.sfen, result.clipboard_copied, copied);
            return true;
        } catch (error) {
            this.clipboard.cancel(session);
            this.clearCopyStatus();
            const status = document.getElementById('copyStatus');
            document.getElementById('copyMessage').textContent = 'SFENの生成に失敗しました。 ' + error.message;
            document.getElementById('copyFallback').hidden = true;
            status.classList.add('is-error');
            status.hidden = false;
            return false;
        }
    }

    /** 補正結果を反映し、検出できた場合は直ちにSFENを生成します。 */
    async applyRecognition(result, session, manual = false) {
        document.getElementById('preview').src = result.preview;
        document.getElementById('previewWrap').hidden = false;
        document.getElementById('cornerActions').hidden = false;

        if (!result.detected) {
            this.clipboard.cancel(session);
            this.detected = false;
            this.showRecognition('盤面を検出できませんでした。手動で四隅を指定してください。', true);
            return;
        }

        this.position.loadRecognition(result.cells);
        this.detected = true;
        this.edited = false;
        this.editor.render();
        const method = manual ? '指定した四隅で補正しました。' : '盤面を検出しました。';
        this.showRecognition(method + ' 未確定 ' + this.position.unknownCount + 'マス。');
        await this.publish(session);
    }

    /** 新しい写真を補正し、認識結果を読み込みます。 */
    async recognize(file, session) {
        this.recognizing = true;
        this.detected = false;
        this.edited = false;
        this.photo = null;
        this.position.reset();
        this.editor.render();
        this.corners.close();
        document.getElementById('cornerActions').hidden = true;
        document.getElementById('previewWrap').hidden = true;
        this.clearCopyStatus();
        this.showRecognition('写真をPCへ送信して盤面を認識しています。');
        this.updateControls();

        try {
            this.photo = await this.recognizer.prepare(file);
            const result = await this.recognizer.recognize(this.photo);
            await this.applyRecognition(result, session);
        } catch (error) {
            this.clipboard.cancel(session);
            this.showRecognition('認識エラー: ' + error.message, true);
        } finally {
            this.recognizing = false;
            this.updateControls();
        }
    }

    /** 補正に使用した元写真で四隅の選択画面を開きます。 */
    async openCorners() {
        if (!this.photo || this.isBusy) return;
        this.openingCorners = true;
        this.updateControls();
        try {
            await this.corners.open(this.photo);
        } catch (error) {
            this.showRecognition('元写真を表示できませんでした。 ' + error.message, true);
        } finally {
            this.openingCorners = false;
            this.updateControls();
        }
    }

    /** 手動指定した四隅で補正し、駒認識とSFEN生成をやり直します。 */
    async recognizeManual(points) {
        if (!this.photo || this.isBusy) return;
        const session = this.clipboard.begin();
        this.recognizing = true;
        this.corners.setBusy(true);
        this.clearCopyStatus();
        this.updateControls();
        try {
            const result = await this.recognizer.recognize(this.photo, points);
            this.corners.close();
            await this.applyRecognition(result, session, true);
        } catch (error) {
            this.clipboard.cancel(session);
            this.corners.showError('補正エラー: ' + error.message);
        } finally {
            this.corners.setBusy(false);
            this.recognizing = false;
            this.updateControls();
        }
    }

    /** 編集した局面を送信し、成功後は変更ボタンを隠します。 */
    async submit() {
        if (!this.detected || !this.edited || this.isBusy) return;
        const session = this.clipboard.begin();
        this.submitting = true;
        this.edited = false;
        this.clearCopyStatus();
        this.updateControls();
        const sent = await this.publish(session);
        if (!sent) this.edited = true;
        this.submitting = false;
        this.updateControls();
    }
}

// HTMLの読み込み後に画面を初期化します。
new PositionPage();
