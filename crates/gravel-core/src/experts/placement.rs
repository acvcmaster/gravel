//! How many experts each tier gets. Which ones they are is for [`super::policy`], and changes all the time.

use gravel_kernels::moe::SLOT_STRIDE;
use gravel_metrics::units;
use std::fmt;
use std::str::FromStr;

/// Hundredths of a percent in the whole.
const WHOLE: u32 = 10_000;

/// `--peer-alloc MAIN,PEER`: the share of the experts on each card. The rest runs in RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shares {
    /// The main card's, in hundredths of a percent.
    main: u32,
    /// The peer's.
    peer: u32,
}

/// Shares that make no sense on any card.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ShareError {
    /// Not two percentages.
    #[error(
        "'{0}' is not MAIN,PEER: two percentages such as 35,65, with at most two decimal places"
    )]
    Form(String),
    /// A card without experts.
    #[error(
        "a share of 0% leaves a card without experts: give each card more, or use one card without \
         the option"
    )]
    Zero,
    /// More than everything.
    #[error("{main}% and {peer}% add up to {total}%, more than 100%", main = percent(*main), peer = percent(*peer), total = percent(*main + *peer))]
    Over {
        /// The main card's share, in hundredths of a percent.
        main: u32,
        /// The peer's.
        peer: u32,
    },
}

/// Hundredths of a percent as a percentage.
fn percent(hundredths: u32) -> f64 {
    f64::from(hundredths) / 100.0
}

/// Parses a percentage into hundredths.
fn hundredths(text: &str) -> Option<u32> {
    let (whole, part) = text.split_once('.').unwrap_or((text, "0"));
    let is_number = |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    if !is_number(whole) || !is_number(part) || part.len() > 2 || whole.len() > 4 {
        return None;
    }

    let part: u32 = format!("{part:0<2}").parse().ok()?;
    Some(whole.parse::<u32>().ok()? * 100 + part)
}

impl Shares {
    /// Shares in hundredths of a percent.
    ///
    /// # Errors
    ///
    /// Fails if one is 0, or they add up to more than 10,000.
    pub fn new((main, peer): (u32, u32)) -> Result<Self, ShareError> {
        if main == 0 || peer == 0 {
            return Err(ShareError::Zero);
        }

        if main.saturating_add(peer) > WHOLE {
            return Err(ShareError::Over { main, peer });
        }

        Ok(Self { main, peer })
    }

    /// The experts that the two cards get of `total`. The boundaries between the tiers are rounded, so that shares of
    /// 100% together cover every expert.
    #[must_use]
    pub fn counts(self, total: usize) -> (usize, usize) {
        let boundary = |share: u32| (total * share as usize + WHOLE as usize / 2) / WHOLE as usize;
        let main = boundary(self.main);
        (main, boundary(self.main + self.peer) - main)
    }
}

impl fmt::Display for Shares {
    /// The form that [`FromStr`] reads.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{},{}", percent(self.main), percent(self.peer))
    }
}

impl FromStr for Shares {
    type Err = ShareError;

    fn from_str(text: &str) -> Result<Self, ShareError> {
        let parsed = text
            .split_once(',')
            .and_then(|(main, peer)| Some((hundredths(main.trim())?, hundredths(peer.trim())?)));
        Self::new(parsed.ok_or_else(|| ShareError::Form(text.to_owned()))?)
    }
}

/// A card, by what it does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Runs the model.
    Main,
    /// Runs only experts.
    Peer,
}

impl fmt::Display for Role {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Main => "main card",
            Self::Peer => "peer",
        })
    }
}

/// What a card has room for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Room {
    /// Bytes free before loading.
    pub free: usize,
    /// Bytes for everything but the experts, spare slots included.
    pub other: usize,
    /// Experts that fit into the rest.
    pub experts: usize,
}

/// A split that cannot be had.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PlacementError {
    /// A share is larger than its card.
    #[error(
        "the share of the {role} is {} experts ({}), but it has {} free and needs {} of them for everything else, so \
         {} experts fit",
        units::count(*wanted as u64),
        units::bytes((wanted * SLOT_STRIDE) as u64),
        units::bytes(room.free as u64),
        units::bytes(room.other as u64),
        units::count(room.experts as u64)
    )]
    Share {
        /// The card.
        role: Role,
        /// Experts of its share.
        wanted: usize,
        /// What it has room for.
        room: Room,
    },
    /// A card that would hold nothing.
    #[error(
        "there is nothing to do for the {role}: {} experts, and the main card has room for {}",
        units::count(*total as u64),
        units::count(*main as u64)
    )]
    Idle {
        /// The card.
        role: Role,
        /// Experts in all.
        total: usize,
        /// What the main card has room for.
        main: usize,
    },
}

/// The experts of each card. The others run in RAM, which holds a copy of all of them anyway.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    /// On the main card.
    pub main: usize,
    /// On the peer.
    pub peer: usize,
}

impl Placement {
    /// Splits `total` experts over a main card and a peer. Without shares the main card fills first, then the peer.
    ///
    /// # Errors
    ///
    /// Fails with the numbers if a share does not fit its card, or a card would be left without experts.
    pub fn new(
        (total, shares, [main, peer]): (usize, Option<Shares>, [Room; 2]),
    ) -> Result<Self, PlacementError> {
        let (on_main, on_peer) = shares.map_or_else(
            || {
                let on_main = main.experts.min(total);
                (on_main, peer.experts.min(total - on_main))
            },
            |shares| shares.counts(total),
        );
        for (role, wanted, room) in [(Role::Main, on_main, main), (Role::Peer, on_peer, peer)] {
            if wanted > room.experts {
                return Err(PlacementError::Share { role, wanted, room });
            }

            if wanted == 0 {
                return Err(PlacementError::Idle {
                    role,
                    total,
                    main: main.experts,
                });
            }
        }

        Ok(Self {
            main: on_main,
            peer: on_peer,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Placement, PlacementError, Role, Room, ShareError, Shares};

    mod shares {
        use super::{ShareError, Shares};

        #[test]
        fn parses_percentages() {
            let shares = |text: &str| text.parse::<Shares>();
            assert_eq!(shares("35,65"), Shares::new((3500, 6500)));
            assert_eq!(shares("12.5, 0.25"), Shares::new((1250, 25)));
            for bad in [
                "", "35", "35,", "a,b", "-1,5", "1e1,5", "1.234,5", "35,60,5", ".5,1",
            ] {
                assert!(matches!(shares(bad), Err(ShareError::Form(_))), "{bad}");
            }
        }

        #[test]
        fn refuses_more_than_everything_and_nothing() {
            let error = "60,50".parse::<Shares>().unwrap_err();
            assert_eq!(
                error.to_string(),
                "60% and 50% add up to 110%, more than 100%"
            );
            assert_eq!("0,50".parse::<Shares>(), Err(ShareError::Zero));
            assert_eq!("50,0".parse::<Shares>(), Err(ShareError::Zero));
        }

        #[test]
        fn whole_shares_cover_every_expert() {
            for main in 1..100 {
                let shares = Shares::new((main * 100, (100 - main) * 100)).unwrap();
                let (main, peer) = shares.counts(10_240);
                assert_eq!(main + peer, 10_240);
            }

            let shares: Shares = "30,50".parse().unwrap();
            assert_eq!(shares.counts(10_240), (3072, 5120));
        }
    }

    mod new {
        use super::{Placement, PlacementError, Role, Room};

        /// A card with room for some experts.
        fn room(experts: usize) -> Room {
            Room {
                free: 12 << 30,
                other: 6 << 30,
                experts,
            }
        }

        #[test]
        fn fills_the_main_card_then_the_peer_then_ram() {
            let split = |main, peer| Placement::new((10_240, None, [room(main), room(peer)]));
            assert_eq!(
                split(3000, 9000),
                Ok(Placement {
                    main: 3000,
                    peer: 7240
                })
            );
            assert_eq!(
                split(3000, 4000),
                Ok(Placement {
                    main: 3000,
                    peer: 4000
                })
            );
            assert!(matches!(
                split(11_000, 4000),
                Err(PlacementError::Idle {
                    role: Role::Peer,
                    ..
                })
            ));
        }

        #[test]
        fn keeps_the_shares_or_refuses_them_with_the_numbers() {
            let split = |shares: &str| {
                let shares = shares.parse().unwrap();
                Placement::new((10_240, Some(shares), [room(3100), room(8000)]))
            };
            assert_eq!(
                split("30,50"),
                Ok(Placement {
                    main: 3072,
                    peer: 5120
                })
            );
            let error = split("60,40").unwrap_err().to_string();
            for part in [
                "main card",
                "6,144 experts (10.1 GiB)",
                "12.0 GiB",
                "3,100 experts fit",
            ] {
                assert!(error.contains(part), "{error}");
            }

            assert!(matches!(
                split("10,90"),
                Err(PlacementError::Share {
                    role: Role::Peer,
                    wanted: 9216,
                    ..
                })
            ));
        }
    }
}
