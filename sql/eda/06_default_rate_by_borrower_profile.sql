-- One table comparing default rates across several borrower/loan characteristics
WITH profile AS (
    SELECT 'Business age' AS dimension, business_age AS segment, defaulted, gross_approved, chargeoff_amount FROM loans
    UNION ALL
    SELECT 'Location', urban_rural, defaulted, gross_approved, chargeoff_amount FROM loans
    UNION ALL
    SELECT 'Revolving line of credit', revolving_line, defaulted, gross_approved, chargeoff_amount FROM loans
    UNION ALL
    SELECT 'Low-doc program', low_doc, defaulted, gross_approved, chargeoff_amount FROM loans
    UNION ALL
    SELECT 'Franchise', CASE WHEN is_franchise = 1 THEN 'Franchise' ELSE 'Independent' END,
           defaulted, gross_approved, chargeoff_amount FROM loans
    UNION ALL
    SELECT 'Collateral', CASE WHEN real_estate_backed = 1 THEN 'Real-estate backed' ELSE 'Not real-estate backed' END,
           defaulted, gross_approved, chargeoff_amount FROM loans
    UNION ALL
    SELECT 'Lender location', CASE WHEN out_of_state_bank = 1 THEN 'Out-of-state bank' ELSE 'In-state bank' END,
           defaulted, gross_approved, chargeoff_amount FROM loans
)
SELECT
    dimension,
    segment,
    count(*)                                                       AS loans,
    round(avg(defaulted) * 100, 2)                                 AS default_rate_pct,
    round(sum(chargeoff_amount) / sum(gross_approved) * 100, 2)    AS loss_rate_pct
FROM profile
GROUP BY dimension, segment
ORDER BY dimension, default_rate_pct DESC;
