
document.addEventListener("DOMContentLoaded", () => {
    "use strict";

    const $ = (selector) => document.querySelector(selector);
    const $$ = (selector) => [...document.querySelectorAll(selector)];

    const mealSelections = {
        Breakfast: new Set(),
        Lunch: new Set(),
        Dinner: new Set()
    };

    let activeMeal = "Breakfast";

    const numberFormat = (value) =>
        Number(value || 0).toLocaleString("en-US");

    const setMessage = (element, message, type = "") => {
        if (!element) return;
        element.textContent = message;
        element.className = `form-message ${type}`.trim();
    };

    async function api(url, options = {}) {
        const response = await fetch(url, {
            ...options,
            headers: {
                ...(options.body ? { "Content-Type": "application/json" } : {}),
                ...(options.headers || {})
            }
        });

        const data = await response.json().catch(() => ({}));

        if (!response.ok) {
            throw new Error(data.error || data.message || "Something went wrong.");
        }

        return data;
    }

    // --------------------------------------------------
    // MEAL MENU AND SELECTION
    // --------------------------------------------------

    function updateMenuSelection() {
        const selected = mealSelections[activeMeal];
        const count = selected.size;

        $("#menu-selected-count").textContent = count;
        $("#menu-count").value = Math.max(1, count);

        const summary = $("#selected-menu-items");

        summary.textContent = count
            ? [...selected].join(", ")
            : "No dishes selected yet";

        $$(".food-card").forEach((card) => {
            const food = card.dataset.food;
            const meal = card.dataset.meal;
            const button = card.querySelector(".menu-select-btn");
            const isSelected = mealSelections[meal]?.has(food);

            card.classList.toggle("selected", Boolean(isSelected));

            if (button) {
                button.textContent = isSelected ? "✓ Selected" : "+ Select";
                button.classList.toggle("selected", Boolean(isSelected));
                button.setAttribute("aria-pressed", String(Boolean(isSelected)));
            }
        });

        $("#record-menu-count").value = Math.max(1, count);
        $("#record-menu-items").value = [...selected].join(", ");
    }

    function switchMeal(meal) {
        if (!mealSelections[meal]) return;

        activeMeal = meal;

        $$("[data-meal-tab]").forEach((tab) => {
            const active = tab.dataset.mealTab === meal;
            tab.classList.toggle("active", active);
            tab.setAttribute("aria-selected", String(active));
        });

        $$("[data-meal-panel]").forEach((panel) => {
            const active = panel.dataset.mealPanel === meal;
            panel.classList.toggle("active", active);
            panel.hidden = !active;
        });

        $("#meal").value = meal;
        updateMenuSelection();
    }

    $$("[data-meal-tab]").forEach((tab) => {
        tab.addEventListener("click", () => {
            switchMeal(tab.dataset.mealTab);
        });
    });

    $$(".menu-select-btn").forEach((button) => {
        button.addEventListener("click", () => {
            const food = button.dataset.food;
            const card = button.closest(".food-card");
            const meal = card.dataset.meal;
            const selection = mealSelections[meal];

            if (selection.has(food)) {
                selection.delete(food);
            } else {
                selection.add(food);
            }

            if (activeMeal !== meal) {
                switchMeal(meal);
            } else {
                updateMenuSelection();
            }
        });
    });

    $("#clear-menu").addEventListener("click", () => {
        mealSelections[activeMeal].clear();
        updateMenuSelection();
    });

    $("#meal").addEventListener("change", (event) => {
        switchMeal(event.target.value);
    });

    // Keep forecast and menu service synchronized.
    switchMeal("Breakfast");

    // --------------------------------------------------
    // OVERVIEW
    // --------------------------------------------------

    async function loadOverview() {
        try {
            const data = await api("/api/overview");

            $("#overview-model").textContent = data.model || "Unavailable";

            const r2 = Number(data.metrics?.R2);
            $("#overview-r2").textContent = Number.isFinite(r2)
                ? `${(r2 * 100).toFixed(2)}%`
                : "—";

            const syntheticRecords =
                data.dataset?.records ??
                data.dataset_records ??
                data.total_records ??
                0;

            const actualRecords =
                data.actual_records ??
                data.actual_record_count ??
                0;

            $("#overview-records").textContent = numberFormat(syntheticRecords);
            $("#overview-actual").textContent = numberFormat(actualRecords);

        } catch (error) {
            $("#overview-model").textContent = "Unavailable";
            console.error("Overview:", error);
        }
    }

    // --------------------------------------------------
    // DEMAND FORECAST
    // --------------------------------------------------

    function showPrediction(data) {
        $("#empty-result").classList.add("hidden");
        $("#prediction-result").classList.remove("hidden");

        const predicted = Number(data.predicted_meals || 0);
        const prepared = Number(data.meals_prepared ?? data.prepared ?? $("#prepared").value ?? 0);

        const surplus = data.surplus ?? Math.max(0, prepared - predicted);
        const shortage = data.shortage ?? Math.max(0, predicted - prepared);

        $("#predicted-meals").textContent = numberFormat(predicted);
        $("#result-prepared").textContent = numberFormat(prepared);
        $("#result-surplus").textContent = numberFormat(surplus);
        $("#result-shortage").textContent = numberFormat(shortage);

        $("#result-insight").textContent =
            data.insight ||
            (surplus > 0
                ? `Your preparation plan may exceed estimated demand by ${numberFormat(surplus)} meals.`
                : shortage > 0
                    ? `Your preparation plan may fall short by ${numberFormat(shortage)} meals.`
                    : "Your planned preparation matches the estimated meal demand.");

        setMessage(
            $("#prediction-message"),
            "Forecast generated successfully.",
            "success-message"
        );
    }

    $("#prediction-form").addEventListener("submit", async (event) => {
        event.preventDefault();

        const selected = mealSelections[activeMeal];

        if (selected.size === 0) {
            setMessage(
                $("#prediction-message"),
                `Please select at least one dish from the ${activeMeal} menu first.`,
                "error-message"
            );
            return;
        }

        const button = $("#predict-button");
        const originalText = button.innerHTML;

        button.disabled = true;
        button.textContent = "Calculating forecast...";

        const payload = {
            day_of_week: $("#day").value,
            meal_type: $("#meal").value,
            menu_item_count: selected.size,
            expected_attendance: Number($("#attendance").value),
            meals_prepared: Number($("#prepared").value)
        };

        try {
            const data = await api("/api/predict", {
                method: "POST",
                body: JSON.stringify(payload)
            });

            showPrediction(data);

        } catch (error) {
            setMessage(
                $("#prediction-message"),
                error.message,
                "error-message"
            );
        } finally {
            button.disabled = false;
            button.innerHTML = originalText;
        }
    });

    // --------------------------------------------------
    // ACTUAL CAFETERIA RECORDS
    // --------------------------------------------------

    const recordDate = $("#record-date");

    function updateRecordDay() {
        if (!recordDate.value) return;

        const date = new Date(`${recordDate.value}T12:00:00`);
        $("#record-day").value = date.toLocaleDateString("en-US", {
            weekday: "long"
        });
    }

    recordDate.value = new Date(
        Date.now() - new Date().getTimezoneOffset() * 60000
    ).toISOString().slice(0, 10);

    updateRecordDay();
    recordDate.addEventListener("change", updateRecordDay);

    $("#record-form").addEventListener("submit", async (event) => {
        event.preventDefault();

        const prepared = Number($("#record-prepared").value);
        const served = Number($("#record-served").value);
        const leftover = Number($("#record-leftover").value);

        if (served + leftover > prepared) {
            setMessage(
                $("#record-message"),
                "Meals served plus leftovers cannot exceed meals prepared.",
                "error-message"
            );
            return;
        }

        const payload = {
            date: $("#record-date").value,
            day_of_week: $("#record-day").value,
            meal_type: $("#record-meal").value,
            expected_attendance: Number($("#record-attendance").value),
            meals_prepared: prepared,
            meals_served: served,
            food_leftover: leftover,
            menu_item_count: Number($("#record-menu-count").value),
            menu_items: $("#record-menu-items").value.trim() || "Not specified"
        };

        const button = $("#save-record-button");
        const originalText = button.innerHTML;

        button.disabled = true;
        button.textContent = "Saving record...";

        try {
            const result = await api("/api/records", {
                method: "POST",
                body: JSON.stringify(payload)
            });

            setMessage(
                $("#record-message"),
                result.message || "Cafeteria record saved successfully.",
                "success-message"
            );

            $("#record-form").reset();

            recordDate.value = new Date(
                Date.now() - new Date().getTimezoneOffset() * 60000
            ).toISOString().slice(0, 10);

            updateRecordDay();

            await Promise.all([
                loadOverview(),
                loadAnalytics()
            ]);

        } catch (error) {
            setMessage(
                $("#record-message"),
                error.message,
                "error-message"
            );
        } finally {
            button.disabled = false;
            button.innerHTML = originalText;
        }
    });

    // --------------------------------------------------
    // ANALYTICS
    // --------------------------------------------------

    function renderBarChart(container, data, emptyMessage) {
        if (!container) return;

        const entries = Object.entries(data || {})
            .filter(([, value]) => Number.isFinite(Number(value)));

        if (!entries.length) {
            container.innerHTML = `<p class="chart-empty">${emptyMessage}</p>`;
            return;
        }

        const maxValue = Math.max(...entries.map(([, value]) => Number(value)), 1);

        container.innerHTML = entries.map(([label, value]) => {
            const numericValue = Number(value);
            const width = Math.max(2, (numericValue / maxValue) * 100);

            return `
                <div class="bar-row">
                    <div class="bar-label">
                        <span>${label}</span>
                        <strong>${numberFormat(numericValue)}</strong>
                    </div>
                    <div class="bar-track">
                        <div class="bar-fill" style="width:${width}%"></div>
                    </div>
                </div>
            `;
        }).join("");
    }

    function renderSources(data) {
        const container = $("#source-breakdown");

        const sources = [
            {
                name: "Synthetic records",
                value: Number(data.synthetic_records || 0),
                className: "source-synthetic"
            },
            {
                name: "Actual records",
                value: Number(data.actual_records || 0),
                className: "source-actual"
            }
        ];

        const total = sources.reduce((sum, item) => sum + item.value, 0);

        container.innerHTML = sources.map((source) => {
            const percentage = total
                ? (source.value / total) * 100
                : 0;

            return `
                <div class="source-item">
                    <div class="source-item-heading">
                        <span>${source.name}</span>
                        <strong>${numberFormat(source.value)}</strong>
                    </div>
                    <div class="source-track">
                        <div class="${source.className}" style="width:${percentage}%"></div>
                    </div>
                </div>
            `;
        }).join("");
    }

    function getAnalyticsFilters() {
        const params = new URLSearchParams();

        const filters = {
            start_date: $("#filter-start").value,
            end_date: $("#filter-end").value,
            meal_type: $("#filter-meal").value,
            day_of_week: $("#filter-day").value,
            source: $("#filter-source").value
        };

        Object.entries(filters).forEach(([key, value]) => {
            if (value && value !== "All") {
                params.set(key, value);
            }
        });

        return params.toString();
    }

    async function loadAnalytics() {
        const status = $("#analytics-status");
        setMessage(status, "Loading analytics...");

        try {
            const query = getAnalyticsFilters();
            const data = await api(`/api/analytics${query ? `?${query}` : ""}`);

            $("#analytics-records").textContent = numberFormat(data.total_records);
            $("#analytics-served").textContent = numberFormat(data.total_served);
            $("#analytics-leftover").textContent = numberFormat(data.total_leftover);
            $("#analytics-attendance").textContent = numberFormat(
                Math.round(data.average_attendance || 0)
            );

            renderBarChart(
                $("#weekday-chart"),
                data.daily,
                "No attendance data for these filters."
            );

            renderBarChart(
                $("#meal-chart"),
                data.meal_breakdown,
                "No meal data for these filters."
            );

            renderSources(data);

            setMessage(
                status,
                `${numberFormat(data.total_records)} records included in this view.`,
                "success-message"
            );

        } catch (error) {
            setMessage(status, error.message, "error-message");
            console.error("Analytics:", error);
        }
    }

    $("#apply-filters").addEventListener("click", loadAnalytics);

    $("#reset-filters").addEventListener("click", () => {
        $("#filter-start").value = "";
        $("#filter-end").value = "";
        $("#filter-meal").value = "All";
        $("#filter-day").value = "All";
        $("#filter-source").value = "All";
        loadAnalytics();
    });

    // --------------------------------------------------
    // MODEL PERFORMANCE
    // --------------------------------------------------

    function renderModelComparison(records) {
        const head = $("#model-table-head");
        const body = $("#model-comparison");

        if (!Array.isArray(records) || !records.length) {
            head.innerHTML = "";
            body.innerHTML = `
                <tr><td>No model comparison data available.</td></tr>
            `;
            return;
        }

        const columns = Object.keys(records[0]);

        head.innerHTML = `
            <tr>${columns.map((column) => `<th>${column.replaceAll("_", " ")}</th>`).join("")}</tr>
        `;

        body.innerHTML = records.map((record) => `
            <tr>
                ${columns.map((column) => {
                    const value = record[column];
                    const display = typeof value === "number"
                        ? Number(value).toFixed(4)
                        : String(value ?? "—");

                    return `<td>${display}</td>`;
                }).join("")}
            </tr>
        `).join("");
    }

    async function loadModel() {
        try {
            const data = await api("/api/model");

            $("#selected-model").textContent = data.model || "Unavailable";

            const metrics = data.metrics || {};

            $("#metric-r2").textContent = Number.isFinite(Number(metrics.R2))
                ? Number(metrics.R2).toFixed(4)
                : "—";

            $("#metric-mae").textContent = Number.isFinite(Number(metrics.MAE))
                ? Number(metrics.MAE).toFixed(3)
                : "—";

            $("#metric-rmse").textContent = Number.isFinite(Number(metrics.RMSE))
                ? Number(metrics.RMSE).toFixed(3)
                : "—";

            renderModelComparison(data.comparison || data.model_comparison || []);

        } catch (error) {
            $("#selected-model").textContent = "Model information unavailable";
            console.error("Model:", error);
        }
    }

    // --------------------------------------------------
    // SIDEBAR NAVIGATION
    // --------------------------------------------------

    const sections = $$(".page-section");
    const navLinks = $$(".nav-link");

    if ("IntersectionObserver" in window) {
        const observer = new IntersectionObserver((entries) => {
            entries.forEach((entry) => {
                if (!entry.isIntersecting) return;

                navLinks.forEach((link) => {
                    const active = link.getAttribute("href") === `#${entry.target.id}`;
                    link.classList.toggle("active", active);
                });
            });
        }, {
            rootMargin: "-20% 0px -65% 0px",
            threshold: 0
        });

        sections.forEach((section) => observer.observe(section));
    }

    // --------------------------------------------------
    // INITIAL LOAD
    // --------------------------------------------------

    Promise.all([
        loadOverview(),
        loadAnalytics(),
        loadModel()
    ]);
});
