-- 03_kpis.sql: attrition KPIs as views over `features`. attrition_rate = share who left (0..1).
CREATE OR REPLACE VIEW kpi_overall AS
SELECT count(*) AS headcount, sum(attrition) AS leavers,
       round(avg(attrition), 4) AS attrition_rate,
       round(median(monthly_income) FILTER (WHERE attrition = 1), 0) AS median_income_leavers,
       round(median(monthly_income) FILTER (WHERE attrition = 0), 0) AS median_income_stayers
FROM features;

CREATE OR REPLACE VIEW kpi_by_department AS
SELECT department, count(*) AS headcount, sum(attrition) AS leavers,
       round(avg(attrition), 4) AS attrition_rate
FROM features GROUP BY department ORDER BY attrition_rate DESC;

CREATE OR REPLACE VIEW kpi_by_job_role AS
SELECT job_role, count(*) AS headcount, sum(attrition) AS leavers,
       round(avg(attrition), 4) AS attrition_rate
FROM features GROUP BY job_role ORDER BY attrition_rate DESC;

CREATE OR REPLACE VIEW kpi_by_overtime AS
SELECT overtime, count(*) AS headcount, sum(attrition) AS leavers,
       round(avg(attrition), 4) AS attrition_rate
FROM features GROUP BY overtime ORDER BY overtime;

CREATE OR REPLACE VIEW kpi_by_tenure_band AS
SELECT tenure_band, count(*) AS headcount, sum(attrition) AS leavers,
       round(avg(attrition), 4) AS attrition_rate
FROM features GROUP BY tenure_band ORDER BY min(years_at_company);

CREATE OR REPLACE VIEW kpi_by_age_band AS
SELECT age_band, count(*) AS headcount, sum(attrition) AS leavers,
       round(avg(attrition), 4) AS attrition_rate
FROM features GROUP BY age_band ORDER BY min(age);
