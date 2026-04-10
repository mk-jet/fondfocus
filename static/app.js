document.addEventListener("DOMContentLoaded", () => {
    const copyButton = document.querySelector("[data-copy-answer]");
    const answerNode = document.querySelector("[data-answer-text]");
    const copyStatus = document.querySelector("[data-copy-status]");

    if (copyButton && answerNode) {
        copyButton.addEventListener("click", async () => {
            const text = answerNode.innerText.trim();

            if (!text) {
                if (copyStatus) {
                    copyStatus.textContent = "Нет текста для копирования";
                }
                return;
            }

            try {
                await navigator.clipboard.writeText(text);
                if (copyStatus) {
                    copyStatus.textContent = "Ответ скопирован";
                }
            } catch (error) {
                if (copyStatus) {
                    copyStatus.textContent = "Не удалось скопировать ответ";
                }
            }

            setTimeout(() => {
                if (copyStatus) {
                    copyStatus.textContent = "";
                }
            }, 2500);
        });
    }

    const toggleButtons = document.querySelectorAll("[data-toggle-target]");

    toggleButtons.forEach((button) => {
        button.addEventListener("click", () => {
            const targetId = button.getAttribute("data-toggle-target");
            const target = document.getElementById(targetId);

            if (!target) {
                return;
            }

            const isHidden = target.hasAttribute("hidden");

            if (isHidden) {
                target.removeAttribute("hidden");
                button.textContent = "Скрыть полный фрагмент";
            } else {
                target.setAttribute("hidden", "");
                button.textContent = "Показать полный фрагмент";
            }
        });
    });
});