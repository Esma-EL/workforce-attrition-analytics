-- 01_clean.sql: raw_hr (all text) -> employees (typed, snake_case, no constant columns).
-- Dropped: EmployeeCount (always 1), Over18 (always 'Y'), StandardHours (always 80); no information.
CREATE OR REPLACE TABLE employees AS
SELECT
    CAST(EmployeeNumber AS INTEGER)           AS employee_id,
    CAST(Age AS INTEGER)                      AS age,
    Gender                                    AS gender,
    MaritalStatus                             AS marital_status,
    CAST(Education AS INTEGER)                AS education,          -- 1 Below College .. 5 Doctor
    EducationField                            AS education_field,
    Department                                AS department,
    JobRole                                   AS job_role,
    CAST(JobLevel AS INTEGER)                 AS job_level,
    BusinessTravel                            AS business_travel,
    CAST(DistanceFromHome AS INTEGER)         AS distance_from_home,
    CAST(MonthlyIncome AS INTEGER)            AS monthly_income,
    CAST(PercentSalaryHike AS INTEGER)        AS percent_salary_hike,
    CAST(StockOptionLevel AS INTEGER)         AS stock_option_level,
    CAST(PerformanceRating AS INTEGER)        AS performance_rating,
    CAST(EnvironmentSatisfaction AS INTEGER)  AS environment_satisfaction,
    CAST(JobSatisfaction AS INTEGER)          AS job_satisfaction,
    CAST(RelationshipSatisfaction AS INTEGER) AS relationship_satisfaction,
    CAST(WorkLifeBalance AS INTEGER)          AS work_life_balance,
    CAST(JobInvolvement AS INTEGER)           AS job_involvement,
    CAST(TrainingTimesLastYear AS INTEGER)    AS training_times_last_year,
    CAST(NumCompaniesWorked AS INTEGER)       AS num_companies_worked,
    CAST(TotalWorkingYears AS INTEGER)        AS total_working_years,
    CAST(YearsAtCompany AS INTEGER)           AS years_at_company,
    CAST(YearsInCurrentRole AS INTEGER)       AS years_in_current_role,
    CAST(YearsSinceLastPromotion AS INTEGER)  AS years_since_last_promotion,
    CAST(YearsWithCurrManager AS INTEGER)     AS years_with_curr_manager,
    OverTime = 'Yes'                          AS overtime,
    CASE Attrition WHEN 'Yes' THEN 1 WHEN 'No' THEN 0 END AS attrition  -- NULL if anything else, caught by tests
FROM raw_hr;
