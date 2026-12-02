-- How did default rates change by the year the loan was approved (the "vintage")?
SELECT
    approval_fy,
    count(*)                                                              AS loans,
    round(avg(defaulted) * 100, 2)                                        AS default_rate_pct,
    round(sum(gross_approved) / 1e6, 1)                                   AS approved_musd,
    round(sum(chargeoff_amount) / nullif(sum(gross_approved), 0) * 100, 2) AS loss_rate_pct
FROM loans
GROUP BY approval_fy
ORDER BY approval_fy;
