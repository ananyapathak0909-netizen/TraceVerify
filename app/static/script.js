
const analyzeBtn = document.getElementById("analyzeBtn");
const claimInput = document.getElementById("claimInput");
const refreshNewsBtn = document.getElementById("refreshNewsBtn");

// ==========================================
// DYNAMIC HEADER
// ==========================================

const screenTitles = {
    investigate: "Investigate a claim",
    evidence: "Evidence explorer",
    analysis: "Verification analysis",
    stability: "Stability & temporal analysis",
    news: "Latest news intelligence",
    about: "About TraceVerify"
};

function initializeDynamicHeader() {
    const topbar = document.querySelector(".topbar");
    const left = document.querySelector(".topbar-left");

    if (!topbar || !left) return;

    const context = left.querySelector(".topbar-context");
    if (context) {
        context.id = "headerBreadcrumb";
    }

    const title = document.createElement("div");
    title.className = "topbar-page-title";
    title.id = "headerPageTitle";
    left.append(title);

    const right = document.createElement("div");
    right.className = "topbar-right";

    const clock = document.createElement("span");
    clock.className = "topbar-clock";
    clock.id = "headerClock";

    const prototype = document.createElement("span");
    prototype.className = "topbar-prototype";
    prototype.textContent = "RESEARCH PROTOTYPE";

    const status = topbar.querySelector(".system-status");

    right.append(clock, prototype);

    if (status) {
        right.append(status);
    }

    topbar.append(right);

    updateHeader("investigate");
    updateClock();
    setInterval(updateClock, 1000);
}

function updateHeader(screenName) {
    const title = document.getElementById("headerPageTitle");
    const breadcrumb = document.getElementById("headerBreadcrumb");

    if (title) {
        title.textContent = screenTitles[screenName] || "TraceVerify";
    }

    if (breadcrumb) {
        breadcrumb.textContent =
            `TRACEVERIFY / WORKSPACE / ${screenName.toUpperCase()}`;
    }
}

function updateClock() {
    const clock = document.getElementById("headerClock");
    if (!clock) return;

    clock.textContent = new Intl.DateTimeFormat("en-IN", {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
        hour12: false
    }).format(new Date());
}

// ==========================================
// NAVIGATION
// ==========================================

function navigateToScreen(screenName) {
    const target = document.querySelector(
        `[data-screen-panel="${screenName}"]`
    );

    if (!target) return;

    document.querySelectorAll("[data-screen-panel]").forEach(screen => {
        screen.classList.toggle(
            "active",
            screen.dataset.screenPanel === screenName
        );
    });

    document.querySelectorAll("[data-screen-target]").forEach(button => {
        const active = button.dataset.screenTarget === screenName;
        button.classList.toggle("active", active);
        button.setAttribute("aria-current", active ? "page" : "false");
    });

    updateHeader(screenName);
    window.scrollTo({ top: 0, behavior: "smooth" });
}

document.querySelectorAll("[data-screen-target]").forEach(button => {
    button.addEventListener("click", () => {
        navigateToScreen(button.dataset.screenTarget);
    });
});

// ==========================================
// GENERAL HELPERS
// ==========================================

function showError(message) {
    const box = document.getElementById("errorBox");
    if (!box) return;

    box.textContent = message;
    box.classList.remove("hidden");
}

function clearError() {
    const box = document.getElementById("errorBox");
    if (!box) return;

    box.classList.add("hidden");
    box.textContent = "";
}

function setText(id, value) {
    const element = document.getElementById(id);
    if (element) element.textContent = value ?? "—";
}

function createElement(tag, className, text) {
    const element = document.createElement(tag);

    if (className) element.className = className;

    if (text !== undefined && text !== null) {
        element.textContent = String(text);
    }

    return element;
}

function getEvidenceKey(item) {
    return `${item.source_url || ""}|${item.evidence_text || ""}`;
}

function getEvidenceLabel(item) {
    if (item.predicted_label) {
        return String(item.predicted_label).toLowerCase();
    }

    const scores = item.nli_scores || {};

    const e = Number(item.entailment_score ?? item.entailment ?? scores.entailment ?? 0);
    const c = Number(item.contradiction_score ?? item.contradiction ?? scores.contradiction ?? 0);
    const n = Number(item.neutral_score ?? item.neutral ?? scores.neutral ?? 0);

    if (e >= c && e >= n) return "entailment";
    if (c >= e && c >= n) return "contradiction";
    return "neutral";
}

function getScore(item, type) {
    const scores = item.nli_scores || {};

    if (type === "entailment") {
        return Number(item.entailment_score ?? item.entailment ?? scores.entailment ?? 0);
    }

    if (type === "contradiction") {
        return Number(item.contradiction_score ?? item.contradiction ?? scores.contradiction ?? 0);
    }

    return Number(item.neutral_score ?? item.neutral ?? scores.neutral ?? 0);
}

// ==========================================
// EVIDENCE RENDERING
// ==========================================

function renderEvidence(data) {
    const feed = document.getElementById("evidenceFeed");
    if (!feed) return;

    feed.innerHTML = "";

    const evidence = data.evidence || [];
    const supporting = data.supporting_evidence || [];
    const contradicting = data.contradicting_evidence || [];

    const selected = new Set(
        [...supporting, ...contradicting].map(getEvidenceKey)
    );

    const neutral = evidence.filter(item =>
        !selected.has(getEvidenceKey(item)) &&
        getEvidenceLabel(item) !== "entailment" &&
        getEvidenceLabel(item) !== "contradiction"
    );

    function createSection(title, records, type) {
        const section = createElement("section", "evidence-section");

        section.append(
            createElement("h3", "evidence-section-title", `${title} (${records.length})`)
        );

        if (!records.length) {
            section.append(
                createElement("p", "empty-state", "No passages in this category.")
            );
        }

        records.forEach((item, index) => {
            const card = createElement("article", `evidence-card ${type}`);
            const meta = createElement("div", "evidence-meta");

            meta.append(
                createElement("span", "", `PASSAGE ${String(index + 1).padStart(2, "0")}`),
                createElement("span", "", type.toUpperCase())
            );

            const text = createElement(
                "div",
                "evidence-text",
                item.evidence_text || "No evidence text available."
            );

            const scores = createElement("div", "evidence-meta");
            scores.style.marginTop = "12px";

            scores.textContent =
                `ENTAILMENT ${(getScore(item, "entailment") * 100).toFixed(1)}% · ` +
                `CONTRADICTION ${(getScore(item, "contradiction") * 100).toFixed(1)}% · ` +
                `NEUTRAL ${(getScore(item, "neutral") * 100).toFixed(1)}%`;

            card.append(meta, text, scores);

            const sourceName =
                item.source_name || item.source_medium || item.domain || "";

            if (sourceName) {
                card.append(createElement("p", "evidence-source-name", sourceName));
            }

            if (item.source_url) {
                try {
                    const url = new URL(item.source_url);

                    if (["http:", "https:"].includes(url.protocol)) {
                        const link = createElement("a", "evidence-link", "OPEN SOURCE ↗");
                        link.href = url.href;
                        link.target = "_blank";
                        link.rel = "noopener noreferrer";
                        card.append(link);
                    }
                } catch {
                    // Ignore invalid URLs.
                }
            }

            section.append(card);
        });

        feed.append(section);
    }

    if (!supporting.length && !contradicting.length && !neutral.length) {
        feed.append(createElement("div", "empty-state", "No evidence passages available."));
        return;
    }

    createSection("SUPPORTING EVIDENCE", supporting, "supporting");
    createSection("CONTRADICTING EVIDENCE", contradicting, "contradicting");
    createSection("NEUTRAL EVIDENCE", neutral, "neutral");
}

// ==========================================
// STABILITY ANALYSIS
// ==========================================

function renderStability(data) {
    const container = document.getElementById("stabilityResults");
    if (!container) return;

    container.innerHTML = "";

    if (!data) {
        container.textContent = "Stability analysis unavailable.";
        return;
    }

    const runs = data.runs || data.prefixes || [];

    if (!runs.length) {
        container.textContent = "No stability runs are available.";
        return;
    }

    runs.forEach(run => {
        const count =
            run.evidence_count ??
            run.top_k ??
            run.k ??
            run.prefix_size ??
            run.n ??
            "—";

        const row = createElement("div", "analysis-row");

        row.append(
            createElement("span", "", `${count} evidence passages`),
            createElement("span", "", run.verdict || "Unavailable")
        );

        container.append(row);
    });

    if (data.stability_score !== undefined) {
        const row = createElement("div", "analysis-row");

        row.append(
            createElement("span", "", "Stability score"),
            createElement("span", "", `${(Number(data.stability_score) * 100).toFixed(1)}%`)
        );

        container.append(row);
    }

    if (data.is_stable !== undefined) {
        const row = createElement("div", "analysis-row");

        row.append(
            createElement("span", "", "Verdict consistency"),
            createElement("span", "", data.is_stable ? "STABLE" : "NOT STABLE")
        );

        container.append(row);
    }

    container.append(
        createElement(
            "p",
            "explanation",
            `${data.interpretation || "Stability interpretation unavailable."} Stability measures consistency across evidence-set sizes, not factual correctness.`
        )
    );
}

// ==========================================
// TEMPORAL ANALYSIS
// ==========================================

function renderTemporal(data) {
    const container = document.getElementById("temporalResults");
    if (!container) return;

    container.innerHTML = "";

    if (!data) {
        container.textContent = "Temporal analysis unavailable.";
        return;
    }

    const fields = [
        ["Total evidence records", data.total_evidence_records],
        ["Valid claim dates", data.valid_date_count],
        ["Missing dates", data.missing_date_count],
        ["Invalid dates", data.invalid_date_count],
        ["Earliest claim date", data.earliest_claim_date],
        ["Latest claim date", data.latest_claim_date],
        ["Date span (days)", data.claim_date_span_days ?? data.date_span_days]
    ];

    fields.forEach(([label, value]) => {
        if (value === undefined || value === null) return;

        const row = createElement("div", "analysis-row");
        row.append(
            createElement("span", "", label),
            createElement("span", "", value)
        );

        container.append(row);
    });

    container.append(
        createElement(
            "p",
            "explanation",
            data.limitation || data.interpretation ||
            "This analysis uses claim-date metadata, not source publication dates."
        )
    );
}

// ==========================================
// MAIN RESULT
// ==========================================

function renderResult(data) {
    const verdict = data.verdict || "Insufficient Evidence";
    const verdictElement = document.getElementById("verdictValue");

    if (verdictElement) {
        verdictElement.textContent = verdict.toUpperCase();
        verdictElement.className = "verdict-value";

        if (verdict === "Supported") {
            verdictElement.classList.add("supported");
        } else if (verdict === "Refuted") {
            verdictElement.classList.add("refuted");
        } else {
            verdictElement.classList.add("insufficient");
        }
    }

    setText("verdictExplanation", data.decision_explanation);

    const scores = data.aggregation_scores || {};
    const evidence = data.evidence || [];
    const supporting = data.supporting_evidence || [];
    const contradicting = data.contradicting_evidence || [];

    const neutralCount = evidence.filter(
        item => getEvidenceLabel(item) === "neutral"
    ).length;

    setText("evidenceMetric", data.retrieval_count ?? data.total_candidate_evidence_count);
    setText("sourcesMetric", data.unique_source_count);

    setText(
        "conflictsMetric",
        scores.contradicting_passages_count ?? contradicting.length
    );

    setText("evidenceCount", `${evidence.length} ANALYZED PASSAGES`);
    setText("supportCount", scores.supporting_passages_count ?? supporting.length);
    setText("contradictCount", scores.contradicting_passages_count ?? contradicting.length);
    setText("neutralCount", neutralCount);
    setText("rerankingStatus", data.reranking_status);

    renderEvidence(data);
    renderStability(data.stability_analysis);
    renderTemporal(data.temporal_analysis);
}

// ==========================================
// CLAIM ANALYSIS
// ==========================================

async function analyzeClaim() {
    const claim = claimInput.value.trim();

    if (!claim) {
        showError("Please enter a claim before starting analysis.");
        return;
    }

    clearError();
    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "ANALYZING...";

    try {
        const response = await fetch("/api/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ claim })
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || "Analysis request failed.");
        }

        renderResult(result);

    } catch (error) {
        showError(error.message || "Unable to connect to TraceVerify.");
    } finally {
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = "ANALYZE CLAIM ↗";
    }
}

// ==========================================
// NEWS
// ==========================================

function formatNewsDate(dateString) {
    if (!dateString) return "DATE UNAVAILABLE";

    const date = new Date(dateString);

    if (Number.isNaN(date.getTime())) {
        return "DATE UNAVAILABLE";
    }

    return date.toLocaleString("en-IN", {
        day: "numeric",
        month: "short",
        year: "numeric",
        hour: "2-digit",
        minute: "2-digit"
    });
}

function renderNews(articles) {
    const feed = document.getElementById("newsFeed");
    if (!feed) return;

    feed.innerHTML = "";

    if (!articles || !articles.length) {
        feed.append(
            createElement("div", "empty-state", "No recent articles are currently available.")
        );
        return;
    }

    articles.forEach(article => {
        const card = createElement("article", "news-card");
        const meta = createElement("div", "news-card-meta");

        meta.append(
            createElement(
                "span",
                "news-publisher",
                article.source_name || article.domain || "UNKNOWN SOURCE"
            ),
            createElement("span", "news-date", formatNewsDate(article.published_at))
        );

        const title = createElement(
            "h3",
            "news-title",
            article.title || "Untitled article"
        );

        const summary = createElement(
            "p",
            "news-summary",
            article.summary || "No article summary is available."
        );

        card.append(meta, title, summary);

        if (article.url) {
            try {
                const url = new URL(article.url);

                if (["https:", "http:"].includes(url.protocol)) {
                    const link = createElement("a", "news-link", "READ ORIGINAL ARTICLE ↗");
                    link.href = url.href;
                    link.target = "_blank";
                    link.rel = "noopener noreferrer";
                    card.append(link);
                }
            } catch {
                // Ignore invalid URLs.
            }
        }

        feed.append(card);
    });
}

async function loadNews() {
    const feed = document.getElementById("newsFeed");
    const status = document.getElementById("newsStatus");

    if (!refreshNewsBtn || !feed || !status) return;

    refreshNewsBtn.disabled = true;
    refreshNewsBtn.textContent = "LOADING...";
    status.textContent = "FETCHING";

    try {
        const response = await fetch("/api/news?limit=15");
        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || "News request failed.");
        }

        renderNews(result.articles);

        setText("newsCount", `${result.count} ARTICLES`);
        setText("newsSource", `SOURCE: ${result.source || "RSS"}`);

        status.textContent =
            result.count > 0 ? "FEED ONLINE" : "NO RECENT ARTICLES";

        status.style.color =
            result.count > 0 ? "var(--green)" : "var(--amber)";

    } catch (error) {
        feed.innerHTML = "";

        feed.append(
            createElement(
                "div",
                "empty-state",
                error.message || "Unable to load the latest news."
            )
        );

        status.textContent = "FEED UNAVAILABLE";
        status.style.color = "var(--amber)";
        setText("newsCount", "0 ARTICLES");

    } finally {
        refreshNewsBtn.disabled = false;
        refreshNewsBtn.textContent = "↻ REFRESH";
    }
}

// ==========================================
// EVENTS AND INITIALIZATION
// ==========================================

if (analyzeBtn) {
    analyzeBtn.addEventListener("click", analyzeClaim);
}

if (claimInput) {
    claimInput.addEventListener("keydown", event => {
        if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            analyzeClaim();
        }
    });
}

if (refreshNewsBtn) {
    refreshNewsBtn.addEventListener("click", loadNews);
}

async function checkBackendHealth() {
    try {
        const response = await fetch("/api/health");
        const data = await response.json();
        const status = document.querySelector(".system-status");

        if (!status) return;

        if (response.ok && data.pipeline_loaded) {
            status.innerHTML = '<i class="status-dot"></i> SYSTEM ONLINE';
        } else {
            status.textContent = "PIPELINE UNAVAILABLE";
            status.style.color = "var(--amber)";
        }
    } catch {
        const status = document.querySelector(".system-status");

        if (status) {
            status.textContent = "BACKEND OFFLINE";
            status.style.color = "var(--amber)";
        }

        showError("Cannot reach the TraceVerify backend.");
    }
}

initializeDynamicHeader();
navigateToScreen("investigate");
checkBackendHealth();
loadNews();
