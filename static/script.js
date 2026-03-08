document.addEventListener('DOMContentLoaded', () => {
    const messagesContainer = document.getElementById('chat-messages');
    const userInput = document.getElementById('user-input');
    const sendBtn = document.getElementById('send-btn');
    const newChatBtn = document.getElementById('new-chat-btn');
    const metaInfo = document.getElementById('meta-info');

    // Initialize or retrieve Session ID
    let sessionId = localStorage.getItem('chatSessionId');
    if (!sessionId) {
        sessionId = 'session_' + Math.random().toString(36).substring(2, 9);
        localStorage.setItem('chatSessionId', sessionId);
    }

    function appendMessage(role, text) {
        const div = document.createElement('div');
        div.className = `message ${role}`;
        div.textContent = text;
        messagesContainer.appendChild(div);
        messagesContainer.scrollTop = messagesContainer.scrollHeight;
        return div;
    }

    async function sendMessage() {
        const text = userInput.value.trim();
        if (!text) return;

        appendMessage('user', text);
        userInput.value = '';
        const loadingMsg = appendMessage('assistant loading', 'Thinking...');

        try {
            const response = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ sessionId, message: text })
            });

            const data = await response.json();
            messagesContainer.removeChild(loadingMsg);

            if (response.ok) {
                appendMessage('assistant', data.reply);
                metaInfo.textContent = `Tokens used: ${data.tokensUsed} | Chunks retrieved: ${data.retrievedChunks}`;
            } else {
                appendMessage('assistant', `Error: ${data.error}`);
            }
        } catch (err) {
            messagesContainer.removeChild(loadingMsg);
            appendMessage('assistant', 'Network error occurred. Please try again.');
        }
    }

    sendBtn.addEventListener('click', sendMessage);
    userInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') sendMessage();
    });

    newChatBtn.addEventListener('click', () => {
        sessionId = 'session_' + Math.random().toString(36).substring(2, 9);
        localStorage.setItem('chatSessionId', sessionId);
        messagesContainer.innerHTML = '<div class="message assistant">Started a new conversation. How can I help?</div>';
        metaInfo.textContent = '';
    });
});