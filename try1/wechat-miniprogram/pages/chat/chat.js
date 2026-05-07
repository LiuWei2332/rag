/**
 * 智能问答 · 小程序聊天页
 *
 * 1) 将下方 API_BASE 改为你的 FastAPI（Render）HTTPS 根地址，勿带末尾斜杠。
 * 2) 微信开发者工具：详情 → 本地设置 → 勾选「不校验合法域名、web-view...」可调试 http://127.0.0.1:8000。
 * 3) 真机/正式版：请在微信公众平台配置 request 合法域名（你的 HTTPS API 域名），且服务端使用 HTTPS。
 *
 * 流式：依赖 wx.request + enableChunked + RequestTask.onChunkReceived（建议基础库 2.20.1+）。
 */

const STORAGE_SESSION_KEY = 'rag_chat_session_id';

/** @type {string} 例如：https://your-service.onrender.com */
const API_BASE = 'https://your-service.onrender.com';

function genId() {
  return `m_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

function decodeChunkData(data) {
  if (data == null) return '';
  if (typeof data === 'string') return data;
  if (typeof ArrayBuffer !== 'undefined' && data instanceof ArrayBuffer) {
    if (typeof TextDecoder !== 'undefined') {
      try {
        return new TextDecoder('utf-8').decode(data);
      } catch (e) {
        return '';
      }
    }
  }
  return '';
}

function nextTick(fn) {
  if (wx.nextTick) {
    wx.nextTick(fn);
    return;
  }
  setTimeout(fn, 0);
}

function parseSseFrames(buffer, onJson) {
  let rest = buffer;
  while (true) {
    const sep = rest.indexOf('\n\n');
    if (sep === -1) break;
    const frame = rest.slice(0, sep);
    rest = rest.slice(sep + 2);
    const lines = frame.split('\n');
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line.startsWith('data:')) continue;
      const raw = line.slice(5).trim();
      if (!raw) continue;
      try {
        const obj = JSON.parse(raw);
        onJson(obj);
      } catch (e) {
        // 忽略非 JSON 行
      }
    }
  }
  return rest;
}

Page({
  data: {
    statusBarHeight: 20,
    navTitle: '智能问答',
    navBgColor: '#1677ff',
    messages: [],
    scrollIntoView: '',
    inputValue: '',
    sending: false,
    keyboardPad: 0,
    sessionId: '',
  },

  _sseBuffer: '',
  _handledByChunk: false,
  _flushTimer: null,
  _pendingDelta: null,
  _keyboardCb: null,

  onLoad() {
    const sys = wx.getSystemInfoSync();
    let sid = wx.getStorageSync(STORAGE_SESSION_KEY);
    if (!sid) {
      sid = genId();
      wx.setStorageSync(STORAGE_SESSION_KEY, sid);
    }
    this.setData({
      statusBarHeight: sys.statusBarHeight || 20,
      sessionId: sid,
      messages: [
        {
          id: genId(),
          role: 'assistant',
          content: '你好，有什么可以帮助你？',
        },
      ],
    });
    this._scrollToBottomSoon();
  },

  onReady() {
    this._keyboardCb = (res) => {
      const h = (res && res.height) || 0;
      this.setData({ keyboardPad: h }, () => this._scrollToBottomSoon());
    };
    if (wx.onKeyboardHeightChange) {
      wx.onKeyboardHeightChange(this._keyboardCb);
    }
  },

  onUnload() {
    if (this._keyboardCb && wx.offKeyboardHeightChange) {
      wx.offKeyboardHeightChange(this._keyboardCb);
    }
    this._keyboardCb = null;
    if (this._flushTimer) {
      clearTimeout(this._flushTimer);
      this._flushTimer = null;
    }
  },

  noop() {},

  onInput(e) {
    this.setData({ inputValue: e.detail.value || '' });
  },

  onInputFocus() {
    this._scrollToBottomSoon();
  },

  onInputBlur() {
    this.setData({ keyboardPad: 0 });
  },

  onSend() {
    const text = (this.data.inputValue || '').trim();
    if (!text || this.data.sending) return;

    const userId = genId();
    const assistantId = genId();
    const nextMessages = this.data.messages.concat([
      { id: userId, role: 'user', content: text },
      { id: assistantId, role: 'assistant', content: '' },
    ]);

    this._sseBuffer = '';
    this._handledByChunk = false;
    this._pendingDelta = Object.create(null);

    this.setData(
      {
        messages: nextMessages,
        inputValue: '',
        sending: true,
      },
      () => this._scrollToBottomSoon()
    );

    this._postChatStream(text, assistantId);
  },

  _postChatStream(message, assistantMsgId) {
    const url = `${API_BASE.replace(/\/+$/, '')}/api/chat`;
    const payload = {
      message,
      session_id: this.data.sessionId,
    };

    const applyEvent = (obj) => {
      if (!obj) return;
      if (obj.done) {
        this._finishSend();
        return;
      }
      if (obj.error) {
        this._appendAssistantError(assistantMsgId, String(obj.error));
        this._finishSend();
        return;
      }
      const c = obj.content;
      if (c) this._appendAssistantDelta(assistantMsgId, String(c));
    };

    const pumpBuffer = (chunkText) => {
      if (!chunkText) return;
      this._sseBuffer += chunkText;
      this._sseBuffer = parseSseFrames(this._sseBuffer, applyEvent);
    };

    const req = wx.request({
      url,
      method: 'POST',
      header: {
        'content-type': 'application/json',
        Accept: 'text/event-stream',
      },
      data: payload,
      enableChunked: true,
      timeout: 600000,
      success: (res) => {
        if (this._handledByChunk) return;
        const code = res.statusCode || 0;
        if (code < 200 || code >= 300) {
          this._appendAssistantError(
            assistantMsgId,
            `请求失败（${code}），请检查 API_BASE 与合法域名配置`
          );
          this._finishSend();
          return;
        }
        const body = decodeChunkData(res.data);
        pumpBuffer(body);
        if (!this.data.sending) return;
        this._finishSend();
      },
      fail: (err) => {
        const msg =
          (err && err.errMsg) ||
          '网络错误：请检查网络、API_BASE、HTTPS 与域名白名单';
        this._appendAssistantError(assistantMsgId, msg);
        this._finishSend();
      },
    });

    if (req && typeof req.onChunkReceived === 'function') {
      req.onChunkReceived((res) => {
        this._handledByChunk = true;
        const chunkText = decodeChunkData(res.data);
        pumpBuffer(chunkText);
      });
    }
  },

  _appendAssistantDelta(assistantMsgId, delta) {
    if (!delta) return;
    const pending = this._pendingDelta || Object.create(null);
    pending[assistantMsgId] = (pending[assistantMsgId] || '') + delta;
    this._pendingDelta = pending;

    if (this._flushTimer) return;
    this._flushTimer = setTimeout(() => {
      this._flushTimer = null;
      const pend = this._pendingDelta;
      this._pendingDelta = Object.create(null);
      const msgs = this.data.messages.map((m) => {
        const add = pend[m.id];
        if (!add) return m;
        return { ...m, content: (m.content || '') + add };
      });
      this.setData({ messages: msgs }, () => this._scrollToBottomSoon());
    }, 60);
  },

  _appendAssistantError(assistantMsgId, errText) {
    const msgs = this.data.messages.map((m) => {
      if (m.id !== assistantMsgId) return m;
      const prefix = m.content ? `${m.content}\n\n` : '';
      return { ...m, content: `${prefix}[错误] ${errText}` };
    });
    this.setData({ messages: msgs }, () => this._scrollToBottomSoon());
  },

  _finishSend() {
    if (this._flushTimer) {
      clearTimeout(this._flushTimer);
      this._flushTimer = null;
    }
    const pend = this._pendingDelta;
    if (pend && Object.keys(pend).length) {
      const msgs = this.data.messages.map((m) => {
        const add = pend[m.id];
        if (!add) return m;
        return { ...m, content: (m.content || '') + add };
      });
      this._pendingDelta = Object.create(null);
      this.setData({ messages: msgs, sending: false }, () =>
        this._scrollToBottomSoon()
      );
      return;
    }
    this.setData({ sending: false }, () => this._scrollToBottomSoon());
  },

  _scrollToBottomSoon() {
    const msgs = this.data.messages;
    if (!msgs.length) return;
    const last = msgs[msgs.length - 1];
    nextTick(() => {
      this.setData({ scrollIntoView: `msg-${last.id}` });
    });
  },
});
