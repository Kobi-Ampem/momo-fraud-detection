//! ledgr's `transaction.created` event (docs/INTERFACE.md in ledgr).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct Party {
    pub account_id: String,
    pub balance_before_minor: i64,
    pub balance_after_minor: i64,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct Event {
    pub event_id: String,
    pub txn_id: String,
    pub created_at: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub amount_minor: i64,
    pub currency: String,
    pub payer: Party,
    pub payee: Party,
}

impl Event {
    /// Hour of day (0 to 23) of `created_at`, which must be UTC: `YYYY-MM-DDTHH:...` ending in
    /// `Z` or `+00:00`. Ghana runs on UTC, so this is also local time there.
    pub fn utc_hour(&self) -> Result<u32, String> {
        let s = self.created_at.as_bytes();
        let utc = self.created_at.ends_with('Z') || self.created_at.ends_with("+00:00");
        let digits =
            |r: std::ops::Range<usize>| s.get(r).is_some_and(|d| d.iter().all(u8::is_ascii_digit));
        if s.len() < 20 || !utc || s[4] != b'-' || s[10] != b'T' || !digits(0..4) || !digits(11..13)
        {
            return Err(format!(
                "created_at {:?} is not an ISO 8601 UTC time",
                self.created_at
            ));
        }
        let hour = u32::from(s[11] - b'0') * 10 + u32::from(s[12] - b'0');
        if hour > 23 {
            return Err(format!("created_at {:?} has hour {hour}", self.created_at));
        }
        Ok(hour)
    }
}
