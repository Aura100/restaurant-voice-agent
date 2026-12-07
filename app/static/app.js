const chatStream = document.getElementById("chat-stream");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const sendBtn = document.getElementById("send-btn");
const newCallBtn = document.getElementById("new-call-btn");
const langSelect = document.getElementById("lang-select");
const providerPill = document.getElementById("provider-pill");
const sessionMeta = document.getElementById("session-meta");

const tabOrder = document.getElementById("tab-order");
const tabMenu = document.getElementById("tab-menu");
const tabKitchen = document.getElementById("tab-kitchen");

let currentSessionId = null;
let isSending = false;

function isArabic(text) {
  return /[\u0600-\u06FF]/.test(text || "");
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str ?? "";
  return div.innerHTML;
}

function appendMessage(role, text, toolCalls = []) {
  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  if (toolCalls.length > 0) {
    const chips = document.createElement("div");
    chips.className = "tool-chips";
    for (const tc of toolCalls) {
      const chip = document.createElement("span");
      chip.className = "tool-chip";
      chip.textContent = tc.name;
      chips.appendChild(chip);
    }
    row.appendChild(chips);
  }

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.dir = isArabic(text) ? "rtl" : "ltr";
  bubble.textContent = text;
  row.appendChild(bubble);

  chatStream.appendChild(row);
  chatStream.scrollTop = chatStream.scrollHeight;
}

function renderOrder(order) {
  if (!order) {
    tabOrder.innerHTML = '<p class="muted">No active order.</p>';
    return;
  }

  const badgeClass =
    order.status === "confirmed"
      ? "badge-confirmed"
      : order.status === "cancelled"
        ? "badge-cancelled"
        : "badge-draft";

  const itemsHtml =
    order.items && order.items.length > 0
      ? order.items
          .map(
            (it) => `
          <div class="receipt-row">
            <div>
              <strong>${it.quantity}x ${escapeHtml(it.name_en)}</strong>
              <div class="muted">${escapeHtml(it.name_ar)}${it.size_label ? ` · ${escapeHtml(it.size_label)}` : ""}</div>
              ${it.options && it.options.length ? `<div class="muted">+ ${escapeHtml(it.options.join(", "))}</div>` : ""}
            </div>
            <strong>${it.line_total} ${escapeHtml(order.currency)}</strong>
          </div>
        `,
          )
          .join("")
      : '<p class="muted">No items added yet.</p>';

  const missingHtml =
    order.missing_fields && order.missing_fields.length > 0 && order.status === "draft"
      ? `<div class="receipt-block">
           <div class="muted"><strong>Still needed before confirmation:</strong> ${escapeHtml(order.missing_fields.join(", "))}</div>
         </div>`
      : "";

  tabOrder.innerHTML = `
    <div class="receipt-block">
      <div class="receipt-row">
        <strong>${escapeHtml(order.order_number)}</strong>
        <span class="badge ${badgeClass}">${escapeHtml(order.status)}</span>
      </div>
      <div class="receipt-row">
        <span class="muted">Type</span>
        <span>${escapeHtml(order.order_type || "unset")}</span>
      </div>
      <div class="receipt-row">
        <span class="muted">Customer</span>
        <span>${escapeHtml(order.customer_name || "unset")} · ${escapeHtml(order.customer_phone || "unset")}</span>
      </div>
      <div class="receipt-row">
        <span class="muted">Address / Zone</span>
        <span>${escapeHtml(order.delivery_address || "unset")}${order.delivery_zone ? ` (${escapeHtml(order.delivery_zone)})` : ""}</span>
      </div>
    </div>

    <div class="receipt-block">
      ${itemsHtml}
    </div>

    <div class="receipt-block">
      <div class="receipt-row">
        <span class="muted">Subtotal</span>
        <span>${order.subtotal} ${escapeHtml(order.currency)}</span>
      </div>
      <div class="receipt-row">
        <span class="muted">Delivery fee</span>
        <span>${order.delivery_fee} ${escapeHtml(order.currency)}</span>
      </div>
      <div class="receipt-row receipt-total">
        <span>Total</span>
        <span>${order.total} ${escapeHtml(order.currency)}</span>
      </div>
    </div>
    ${missingHtml}
  `;
}

async function loadMenu() {
  const res = await fetch("/api/menu");
  const data = await res.json();
  const currency = data.restaurant.currency;

  tabMenu.innerHTML = data.categories
    .map(
      (cat) => `
      <div class="menu-cat">
        <h3>${escapeHtml(cat.name_en)} · ${escapeHtml(cat.name_ar)}</h3>
        ${cat.items
          .map(
            (it) => `
            <div class="menu-item-row">
              <div>
                <strong>${escapeHtml(it.name_en)}</strong>
                <div class="muted">${escapeHtml(it.name_ar)} · from ${it.base_price} ${escapeHtml(currency)}</div>
              </div>
              <button
                class="toggle-btn ${it.available ? "" : "off"}"
                type="button"
                data-sku="${escapeHtml(it.sku)}"
                data-available="${it.available}"
              >
                ${it.available ? "Available" : "Unavailable"}
              </button>
            </div>
          `,
          )
          .join("")}
      </div>
    `,
    )
    .join("");

  for (const btn of tabMenu.querySelectorAll(".toggle-btn")) {
    btn.addEventListener("click", async () => {
      const sku = btn.dataset.sku;
      const nextAvail = btn.dataset.available !== "true";
      await fetch(`/api/menu/items/${encodeURIComponent(sku)}/availability`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ available: nextAvail }),
      });
      await loadMenu();
    });
  }
}

async function loadKitchen() {
  const [ordersRes, escRes] = await Promise.all([fetch("/api/orders"), fetch("/api/escalations")]);
  const ordersData = await ordersRes.json();
  const escData = await escRes.json();

  const ordersHtml =
    ordersData.orders.length > 0
      ? ordersData.orders
          .slice(0, 10)
          .map(
            (o) => `
            <div class="receipt-block">
              <div class="receipt-row">
                <strong>${escapeHtml(o.order_number)}</strong>
                <span class="badge ${o.status === "confirmed" ? "badge-confirmed" : o.status === "cancelled" ? "badge-cancelled" : "badge-draft"}">${escapeHtml(o.status)}</span>
              </div>
              <div class="muted">${escapeHtml(o.customer_name || "Guest")} · ${escapeHtml(o.order_type || "unset")} · ${o.total} ${escapeHtml(o.currency)}</div>
            </div>
          `,
          )
          .join("")
      : '<p class="muted">No orders recorded yet.</p>';

  const escHtml =
    escData.escalations.length > 0
      ? escData.escalations
          .map(
            (e) => `
            <div class="receipt-block">
              <strong>Escalation: ${escapeHtml(e.reason)}</strong>
              <div class="muted">${escapeHtml(e.summary)}</div>
            </div>
          `,
          )
          .join("")
      : '<p class="muted">No staff callbacks logged.</p>';

  tabKitchen.innerHTML = `
    <h3>Recent Orders</h3>
    ${ordersHtml}
    <h3>Staff Callback Requests</h3>
    ${escHtml}
  `;
}

async function startNewSession() {
  chatStream.innerHTML = "";
  const lang = langSelect.value;
  const res = await fetch("/api/chat/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ language: lang, caller_phone: "+201000000000" }),
  });
  const data = await res.json();
  currentSessionId = data.session_id;
  sessionMeta.textContent = `Session ${data.session_id} · ${data.order_number}`;
  appendMessage("assistant", data.greeting);

  const stateRes = await fetch(`/api/chat/sessions/${encodeURIComponent(currentSessionId)}`);
  const stateData = await stateRes.json();
  renderOrder(stateData.order);
  await loadKitchen();
}

async function sendMessage(text) {
  if (!currentSessionId || !text.trim() || isSending) return;
  isSending = true;
  sendBtn.disabled = true;
  appendMessage("user", text);

  const typing = document.createElement("div");
  typing.className = "typing-dots";
  typing.textContent = "Agent is thinking...";
  chatStream.appendChild(typing);
  chatStream.scrollTop = chatStream.scrollHeight;

  try {
    const res = await fetch(`/api/chat/sessions/${encodeURIComponent(currentSessionId)}/message`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text }),
    });
    typing.remove();
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Request failed" }));
      appendMessage("assistant", `Error: ${err.detail || res.statusText}`);
      return;
    }
    const data = await res.json();
    appendMessage("assistant", data.reply, data.tool_calls_executed || []);
    renderOrder(data.order);
    await loadKitchen();
  } catch (err) {
    typing.remove();
    appendMessage("assistant", `Network error: ${err.message}`);
  } finally {
    isSending = false;
    sendBtn.disabled = false;
    chatInput.focus();
  }
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = chatInput.value.trim();
  if (!text) return;
  chatInput.value = "";
  await sendMessage(text);
});

newCallBtn.addEventListener("click", startNewSession);

for (const chip of document.querySelectorAll(".chip-btn")) {
  chip.addEventListener("click", () => {
    chatInput.value = chip.dataset.prompt || "";
    chatInput.focus();
  });
}

for (const tabBtn of document.querySelectorAll(".tab-btn")) {
  tabBtn.addEventListener("click", async () => {
    for (const b of document.querySelectorAll(".tab-btn")) {
      b.classList.remove("active");
    }
    tabBtn.classList.add("active");
    const target = tabBtn.dataset.tab;
    tabOrder.hidden = target !== "order";
    tabMenu.hidden = target !== "menu";
    tabKitchen.hidden = target !== "kitchen";
    if (target === "menu") await loadMenu();
    if (target === "kitchen") await loadKitchen();
  });
}

async function init() {
  const healthRes = await fetch("/health");
  const health = await healthRes.json();
  providerPill.textContent = `LLM: ${health.llm_provider}`;
  await Promise.all([startNewSession(), loadMenu()]);
}

init();
