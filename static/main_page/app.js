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
        this.board[row][column] = piece;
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

    /** 空きマスを数字にまとめ、盤面と持ち駒をSFENに変換します。 */
    toSfen() {
        if (this.unknownCount) return null;

        const ranks = this.board.map((rank) => {
            let text = '';
            let empty = 0;
            for (const piece of rank) {
                if (!piece) {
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
        // 未確定マスがある間は、不完全なSFENの代わりに確認を促します。
        const count = this.position.unknownCount;
        document.getElementById('sfen').textContent = count
            ? `未確定のマスが${count}個あります。盤面を確認してください。`
            : this.position.toSfen();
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
                // 成り駒には印を付け、後手の駒は180度回転させます。
                if (piece.startsWith('+')) {
                    square.append(createElement('span', 'promoted', '+'));
                }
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

        const sides = target.type === 'hand' ? [target.side] : ['b', 'w'];
        const types = target.type === 'hand' ? HAND_TYPES : BOARD_TYPES;
        for (const side of sides) {
            // 先後それぞれの選択肢をグループにまとめます。
            const group = createElement('section', 'picker-group');
            const label = createElement('div', 'section-label muted-text',
                `${side === 'b' ? '☗' : '☖'} ${sideName(side)}の駒`);
            const grid = createElement('div', 'picker-grid');
            for (const type of types) {
                const piece = side === 'b' ? type : type.toLowerCase();
                const button = createElement('button', 'pick', `${pieceName(type)} ${type}`);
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
        if (this.target.type === 'board') {
            this.position.setSquare(this.target.row, this.target.column, piece);
        } else if (piece) {
            // 持ち駒は先後にかかわらず大文字の基本駒記号で保持します。
            this.position.changeHand(this.target.side, piece.toUpperCase(), 1);
        }
        this.closePicker();
        this.onChange();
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
        // 縦横比を保ち、長辺が上限を超えるときだけ縮小します。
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

    /** 変換した写真を送り、補正画像と各マスの認識結果を取得します。 */
    async recognize(file) {
        const photo = await this.prepare(file);
        return requestJson('/api/recognize', {
            method: 'POST',
            headers: { 'Content-Type': 'image/jpeg' },
            body: photo,
        });
    }
}

/** 写真認識と盤面編集、送信の画面全体の流れを管理します。 */
class PositionPage {
    /** 各機能を組み合わせ、写真選択と送信の操作を登録します。 */
    constructor() {
        this.position = new ShogiPosition();
        this.recognizer = new PhotoRecognizer();
        this.editor = new BoardEditor(this.position, () => this.positionChanged());
        this.detected = false;
        this.edited = false;
        this.recognizing = false;
        this.submitting = false;
        this.revision = 0;
        this.photoInput = document.getElementById('photo');
        this.photoButton = document.getElementById('takePhoto');
        this.submitButton = document.getElementById('submitBoard');

        // 同じ写真も選び直せるよう、選択を開く前に入力を空にします。
        this.photoButton.addEventListener('click', () => {
            this.photoInput.value = '';
            this.photoInput.click();
        });
        this.photoInput.addEventListener('change', () => {
            const [file] = this.photoInput.files;
            if (file && !this.recognizing && !this.submitting) void this.recognize(file);
        });
        this.submitButton.addEventListener('click', () => void this.submit());

        this.editor.render();
        this.updateControls();
    }

    /** 編集を記録し、表示と送信ボタンを更新します。 */
    positionChanged() {
        this.edited = true;
        this.revision += 1;
        this.editor.render();
        this.updateControls();
    }

    /** 認識状態と未確定マスを確認し、操作ボタンの状態を更新します。 */
    updateControls() {
        this.photoButton.disabled = this.recognizing || this.submitting;
        this.photoButton.textContent = this.recognizing ? '写真を読み込んでいます…' : '写真を撮る';
        this.submitButton.disabled = !this.detected || !this.edited
            || this.position.unknownCount > 0 || this.recognizing || this.submitting;
        this.submitButton.textContent = this.submitting ? '送信しています…' : '盤面を送信';
    }

    /** 処理状況を表示し、エラー時は色を切り替えます。 */
    showStatus(id, message, isError = false) {
        const status = document.getElementById(id);
        status.textContent = message;
        status.classList.toggle('is-error', isError);
        status.hidden = false;
    }

    /** 写真を認識し、補正画像と盤面を画面へ反映します。 */
    async recognize(file) {
        this.recognizing = true;
        this.detected = false;
        this.edited = false;
        document.getElementById('positionStatus').hidden = true;
        document.getElementById('previewWrap').hidden = true;
        this.showStatus('recognition', '写真をPCへ送信して盤面を認識しています。');
        this.updateControls();

        try {
            const result = await this.recognizer.recognize(file);
            this.position.loadRecognition(result.cells);
            this.detected = Boolean(result.detected);
            // 新しい認識結果は、表示後に確認・編集するまで送信できません。
            this.edited = false;
            document.getElementById('preview').src = result.preview;
            document.getElementById('previewWrap').hidden = false;
            this.editor.render();

            const message = this.detected
                ? `盤面を検出しました（スコア ${result.grid_score}）。`
                : '盤面の四隅を検出できませんでした。';
            this.showStatus('recognition',
                `${message} 要確認 ${this.position.unknownCount}マス。`, !this.detected);
        } catch (error) {
            this.showStatus('recognition', `認識エラー: ${error.message}`, true);
        } finally {
            this.recognizing = false;
            this.updateControls();
        }
    }

    /** 編集した局面を送り、PC側のクリップボードへのコピー結果を表示します。 */
    async submit() {
        if (this.submitButton.disabled) return;
        this.submitting = true;
        // 送信中にさらに編集された場合は、その編集を送信済みにしません。
        const submittedRevision = this.revision;
        this.updateControls();
        this.showStatus('positionStatus', 'SFENを生成しています。');

        try {
            const result = await requestJson('/api/position', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(this.position.payload),
            });
            const message = result.clipboard_copied
                ? 'SFENをPCのクリップボードにコピーしました。'
                : 'PCのクリップボードへコピーできませんでした。';
            this.showStatus('positionStatus', message, !result.clipboard_copied);
            if (this.revision === submittedRevision) this.edited = false;
        } catch (error) {
            this.showStatus('positionStatus', `送信エラー: ${error.message}`, true);
        } finally {
            this.submitting = false;
            this.updateControls();
        }
    }
}

// HTMLの読み込み後に画面を初期化します。
new PositionPage();
