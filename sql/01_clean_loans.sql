-- =====================================================================
-- 01_clean_loans.sql
-- Turns the raw SBA file (899K loans, messy text formats) into one clean,
-- typed, analysis-ready table called `loans`.
-- {{RAW_FILE}} is replaced with the real file path by src/01_clean_data.py
-- =====================================================================

-- Reusable helpers -----------------------------------------------------
-- "$60,000.00 "  ->  60000.00
CREATE OR REPLACE MACRO to_money(x) AS TRY_CAST(regexp_replace(x, '[^0-9.]', '', 'g') AS DOUBLE);
-- " 2.0" -> 2   (handles blanks, decimals and stray spaces)
CREATE OR REPLACE MACRO to_int(x) AS TRY_CAST(TRY_CAST(trim(x) AS DOUBLE) AS INTEGER);

-- Step 1: load every column as text so a messy value can never crash the load
CREATE OR REPLACE TABLE raw AS
SELECT *
FROM read_csv('{{RAW_FILE}}',
              header = true,
              all_varchar = true,
              encoding = 'latin-1',
              ignore_errors = true);

-- Step 2: type, standardize and engineer features --------------------------
CREATE OR REPLACE TABLE loans AS
WITH typed AS (
    SELECT
        trim(LoanNr_ChkDgt)                                              AS loan_id,
        upper(trim(State))                                               AS state,
        upper(trim(BankState))                                           AS bank_state,
        TRY_CAST(left(trim(NAICS), 2) AS INTEGER)                        AS naics_2,
        TRY_CAST(regexp_replace(ApprovalFY, '[^0-9]', '', 'g') AS INTEGER) AS approval_fy,  -- fixes values like '1976A'
        to_int(Term)                                                     AS term_months,
        to_int(NoEmp)                                                    AS num_employees,
        to_int(NewExist)                                                 AS new_exist,
        to_int(CreateJob)                                                AS jobs_created,
        to_int(RetainedJob)                                              AS jobs_retained,
        to_int(FranchiseCode)                                            AS franchise_code,
        to_int(UrbanRural)                                               AS urban_rural_code,
        upper(trim(RevLineCr))                                           AS rev_line_raw,
        upper(trim(LowDoc))                                              AS low_doc_raw,
        to_money(GrAppv)                                                 AS gross_approved,
        to_money(SBA_Appv)                                               AS sba_guaranteed,
        to_money(ChgOffPrinGr)                                           AS chargeoff_raw,
        regexp_replace(upper(coalesce(MIS_Status, '')), '[^A-Z]', '', 'g') AS status   -- 'P I F' -> 'PIF'
    FROM raw
)
SELECT
    loan_id,
    state,
    approval_fy,
    CASE
        WHEN naics_2 = 11 THEN 'Agriculture & Forestry'
        WHEN naics_2 = 21 THEN 'Mining, Oil & Gas'
        WHEN naics_2 = 22 THEN 'Utilities'
        WHEN naics_2 = 23 THEN 'Construction'
        WHEN naics_2 IN (31, 32, 33) THEN 'Manufacturing'
        WHEN naics_2 = 42 THEN 'Wholesale Trade'
        WHEN naics_2 IN (44, 45) THEN 'Retail Trade'
        WHEN naics_2 IN (48, 49) THEN 'Transportation & Warehousing'
        WHEN naics_2 = 51 THEN 'Information'
        WHEN naics_2 = 52 THEN 'Finance & Insurance'
        WHEN naics_2 = 53 THEN 'Real Estate & Rental'
        WHEN naics_2 = 54 THEN 'Professional & Technical Services'
        WHEN naics_2 = 55 THEN 'Management of Companies'
        WHEN naics_2 = 56 THEN 'Admin & Support Services'
        WHEN naics_2 = 61 THEN 'Educational Services'
        WHEN naics_2 = 62 THEN 'Health Care & Social Assistance'
        WHEN naics_2 = 71 THEN 'Arts, Entertainment & Recreation'
        WHEN naics_2 = 72 THEN 'Accommodation & Food Services'
        WHEN naics_2 = 81 THEN 'Other Services'
        WHEN naics_2 = 92 THEN 'Public Administration'
        ELSE 'Unknown'
    END                                                                  AS sector,
    term_months,
    coalesce(num_employees, 0)                                           AS num_employees,
    CASE new_exist WHEN 1 THEN 'Existing' WHEN 2 THEN 'New' ELSE 'Unknown' END AS business_age,
    coalesce(jobs_created, 0)                                            AS jobs_created,
    coalesce(jobs_retained, 0)                                           AS jobs_retained,
    CASE WHEN franchise_code > 1 THEN 1 ELSE 0 END                       AS is_franchise,       -- 0/1 = not a franchise
    CASE urban_rural_code WHEN 1 THEN 'Urban' WHEN 2 THEN 'Rural' ELSE 'Undefined' END AS urban_rural,
    CASE rev_line_raw WHEN 'Y' THEN 'Yes' WHEN 'N' THEN 'No' ELSE 'Unknown' END AS revolving_line,
    CASE low_doc_raw  WHEN 'Y' THEN 'Yes' WHEN 'N' THEN 'No' ELSE 'Unknown' END AS low_doc,
    CASE WHEN coalesce(bank_state, '') <> '' AND state <> bank_state THEN 1 ELSE 0 END AS out_of_state_bank,
    CASE WHEN term_months >= 240 THEN 1 ELSE 0 END                       AS real_estate_backed, -- 20+ yr terms = real-estate collateral
    gross_approved,
    least(coalesce(sba_guaranteed, 0) / gross_approved, 1.0)             AS sba_guarantee_pct,
    CASE WHEN status = 'CHGOFF' THEN coalesce(chargeoff_raw, 0) ELSE 0 END AS chargeoff_amount,
    CASE WHEN status = 'CHGOFF' THEN 1 ELSE 0 END                        AS defaulted           -- TARGET
FROM typed
WHERE status IN ('PIF', 'CHGOFF')          -- known outcome only
  AND gross_approved > 0
  AND term_months IS NOT NULL
  AND approval_fy BETWEEN 1990 AND 2014
  AND coalesce(state, '') <> ''
QUALIFY row_number() OVER (PARTITION BY loan_id ORDER BY approval_fy) = 1;   -- drop duplicate loan IDs
