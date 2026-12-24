const messageInput = document.getElementById("messageInput");
const sendButton = document.getElementById("sendButton");
const fileInput = document.getElementById("fileInput");
const uploadButton = document.getElementById("uploadButton");
const messages = document.getElementById("messages");
const welcome = document.getElementById("welcome");
const newChatButton = document.getElementById("newChat");
const chatHistory = document.getElementById("chatHistory");

let isSending = false;

// Add a message to the conversation
function addMessage(text, sender) {
    const message = document.createElement("div");

    message.className = `message ${sender}`;
    message.textContent = text;

    messages.appendChild(message);
    messages.scrollTop = messages.scrollHeight;

    return message;
}

// Update the send button state
function setSendingState(sending) {
    isSending = sending;
    sendButton.disabled = sending;
    messageInput.disabled = sending;

    sendButton.setAttribute("aria-busy", String(sending));
}

// Send message to Flask and Ollama
async function sendMessage() {
    const text = messageInput.value.trim();

    if (!text || isSending) return;

    welcome.hidden = true;

    addMessage(text, "user");

    messageInput.value = "";
    messageInput.style.height = "auto";

    setSendingState(true);

    const loadingMessage = addMessage(
        "VYAS AI is preparing your response...",
        "assistant"
    );

    loadingMessage.classList.add("loading");

    try {
        const response = await fetch("/api/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                message: text
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.reply || "Request failed.");
        }

        loadingMessage.classList.remove("loading");
        loadingMessage.textContent =
            data.reply || "No response received.";

    } catch (error) {
        loadingMessage.classList.remove("loading");

        loadingMessage.textContent =
            error.message || "Unable to connect to VYAS AI.";

        loadingMessage.classList.add("error");

        console.error("VYAS AI error:", error);

    } finally {
        setSendingState(false);
        messageInput.focus();
        messages.scrollTop = messages.scrollHeight;
    }
}
// Open the file selector
uploadButton.addEventListener("click", () => {
    fileInput.click();
});

// Display selected filename


// Upload selected PDF to Flask
fileInput.addEventListener("change", async () => {
    const file = fileInput.files[0];

    if (!file) return;

    if (!file.name.toLowerCase().endsWith(".pdf")) {
        uploadButton.title = "Only PDF files are supported.";
        fileInput.value = "";
        return;
    }

    if (file.size > 1024 * 1024 * 1024) {
        uploadButton.title = "File exceeds the 1 GB limit.";
        fileInput.value = "";
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    uploadButton.disabled = true;
    uploadButton.title = "Uploading PDF...";

    try {
        const response = await fetch("/api/upload", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Upload failed.");
        }

        uploadButton.title =
            `Uploaded: ${data.file_name}`;

        console.log("VYAS AI upload result:", data);

        if (data.classification === "judgment") {
            alert(
                `Judgment uploaded successfully!\n` +
                `Paragraphs saved: ${data.paragraphs_saved}`
            );
        } else {
            alert(
                `Document uploaded successfully!\n` +
                `Document type: ${data.classification}\n` +
                `Text extracted and saved successfully.`
            );
        }

    } catch (error) {
        uploadButton.title = error.message;

        console.error("VYAS AI upload error:", error);

        alert(error.message);

    } finally {
        uploadButton.disabled = false;
        fileInput.disabled = false;
        fileInput.value = "";
    }
});


// Send button
sendButton.addEventListener("click", sendMessage);

// Enter sends; Shift + Enter creates a new line
messageInput.addEventListener("keydown", function(event) {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendMessage();
    }
});

// Automatically adjust textarea height
messageInput.addEventListener("input", function() {
    this.style.height = "auto";
    this.style.height = Math.min(this.scrollHeight, 180) + "px";
});

// Suggested legal tasks
document.querySelectorAll(".suggestion").forEach(button => {
    button.addEventListener("click", () => {
        messageInput.value = button.textContent.trim();
        messageInput.focus();
    });
});

// Start a new conversation
newChatButton.addEventListener("click", () => {
    if (isSending) return;

    messages.replaceChildren();

    welcome.hidden = false;

    messageInput.value = "";
    messageInput.style.height = "auto";
    messageInput.focus();
});

// Initialize icons
if (window.lucide) {
    lucide.createIcons();
}