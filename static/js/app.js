document.addEventListener("DOMContentLoaded", () => {
  // Rice variety prediction
  const riceForm = document.getElementById("riceForm");
  if (riceForm) {
    riceForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const fd = new FormData(riceForm);
      const res = await fetch(riceForm.action, { method: "POST", body: fd });
      const data = await res.json();
      document.getElementById("result").innerHTML = `<p><b>Prediction:</b> ${
        data.prediction
      } ✅</p>
         <p><b>Confidence:</b> ${(data.confidence * 100).toFixed(2)}%</p>
         <p><b>Info:</b> ${data.info}</p>`;
    });
  }

  // Disease prediction
  const diseaseForm = document.getElementById("diseaseForm");
  if (diseaseForm) {
    diseaseForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const fd = new FormData(diseaseForm);
      const res = await fetch(diseaseForm.action, { method: "POST", body: fd });
      const data = await res.json();
      document.getElementById("result").innerHTML = `<p><b>Prediction:</b> ${
        data.prediction
      } 🚨</p>
         <p><b>Confidence:</b> ${(data.confidence * 100).toFixed(2)}%</p>
         <p><b>Info:</b> ${data.info}</p>`;
    });
  }

  // Chatbot
  const chatForm = document.getElementById("chatForm");
  if (chatForm) {
    chatForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const fd = new FormData(chatForm);
      const res = await fetch(chatForm.action, { method: "POST", body: fd });
      const data = await res.json();
      document.getElementById("chatAnswer").innerText = data.answer;
    });
  }
});
