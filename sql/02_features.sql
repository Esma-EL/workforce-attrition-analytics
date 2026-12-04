-- 02_features.sql: employees -> features (one row per employee, target `attrition` kept alongside).
CREATE OR REPLACE TABLE features AS
SELECT
    e.*,
    CASE WHEN age < 30 THEN '<30' WHEN age < 40 THEN '30-39'
         WHEN age < 50 THEN '40-49' ELSE '50+' END                        AS age_band,
    CASE WHEN years_at_company < 2 THEN '0-1' WHEN years_at_company < 5 THEN '2-4'
         WHEN years_at_company < 10 THEN '5-9' ELSE '10+' END             AS tenure_band,
    -- pay relative to peers at the same job level (1.0 = average for the level)
    monthly_income / AVG(monthly_income) OVER (PARTITION BY job_level)    AS income_vs_level,
    -- share of tenure spent since last promotion / with current manager; NULL for first-year staff
    years_since_last_promotion / NULLIF(years_at_company, 0)              AS promo_gap_ratio,
    years_with_curr_manager    / NULLIF(years_at_company, 0)              AS manager_tenure_ratio,
    (environment_satisfaction + job_satisfaction
        + relationship_satisfaction + work_life_balance) / 4.0            AS satisfaction_avg
FROM employees e;
