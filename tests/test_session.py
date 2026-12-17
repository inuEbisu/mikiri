"""Constructed MJAI hands for calls, hand endings and action projection."""

import numpy as np
import pytest

from mikiri import MikiriLibrary, MikiriMjaiSession, MikiriModelHandle

FOUR_PLAYER_INPUTS = {"bot": "B"}
THREE_PLAYER_INPUTS = {"bot": "B"}

# Tile action families shared by both profiles.
TEDASHI, TSUMOGIRI, KAN, TSUMO, RON, PON = 0, 2, 8, 9, 10, 11


def test_atomic_riichi_bridge_and_probe(four_player: MikiriModelHandle) -> None:
    sess = four_player.new_mjai_session(seat = 0, east_only = False, top_k = 5, **FOUR_PLAYER_INPUTS)
    twin = four_player.new_mjai_session(seat = 0, east_only = False, top_k = 5, **FOUR_PLAYER_INPUTS)

    start_ev = {
        "type": "start_kyoku",
        "bakaze": "E",
        "dora_marker": "1m",
        "kyoku": 1,
        "honba": 0,
        "kyotaku": 0,
        "oya": 0,
        "scores": [25000, 25000, 25000, 25000],
        "tehais": [
            ["1m", "2m", "3m", "4p", "5p", "6p", "1s", "2s", "3s", "5p", "5pr", "5s", "5s"],
            ["?"] * 13, ["?"] * 13, ["?"] * 13,
        ],
    }
    tsumo_ev = {"type": "tsumo", "actor": 0, "pai": "5s"}

    # Transfer the decision before the reach echo.
    res = sess.feed([start_ev, tsumo_ev])
    twin.apply_event_only(start_ev)
    twin.apply_event_only(tsumo_ev)
    assert twin.import_cache(sess.export_cache())
    assert res["acted"] is True
    assert res["frames_consumed"] == 1
    assert res["reply"] == {"type": "reach", "actor": 0}
    assert res["top_k"][0]["mjai"]["type"] == "reach_dahai"
    assert res["top_k"][0]["mjai"]["pai"] == "5pr"

    # Run a read-only probe on `sess` before the reach echo; verify probe does NOT mutate sess state.
    probe_res = sess.probe([{"type": "dahai", "actor": 0, "pai": "5s", "tsumogiri": True}])
    assert probe_res["frames_consumed"] == 1
    assert probe_res["acted"] is False  # seat 0 just discarded; idle in claim window

    # Now echo `reach` to both `sess` and `twin`: must return cached `dahai` with 0 extra forward frames!
    echo = {"type": "reach", "actor": 0}
    r_sess = sess.feed(echo)
    r_twin = twin.feed(echo)
    assert r_sess["acted"] is True
    assert r_sess["frames_consumed"] == 0
    assert r_sess["reply"] == {"type": "dahai", "actor": 0, "pai": "5pr", "tsumogiri": False}
    assert r_sess == r_twin
    replay = four_player.new_mjai_session(seat = 0, **FOUR_PLAYER_INPUTS)
    for ev in (start_ev, tsumo_ev, echo):
        replay.apply_event_only(ev)
    assert replay.import_cache(twin.export_cache())
    assert not replay.feed(echo)["acted"]


def test_malformed_calls_and_seats(lib: MikiriLibrary, four_player: MikiriModelHandle) -> None:
    with pytest.raises(RuntimeError, match = "seat out of range"):
        four_player.new_mjai_session(seat = 4, **FOUR_PLAYER_INPUTS)

    sess = four_player.new_mjai_session(seat = 0, **FOUR_PLAYER_INPUTS)
    with pytest.raises(RuntimeError, match = "seat out of range"):
        sess.feed({"type": "tsumo", "actor": 99, "pai": "1m"})
    with pytest.raises(RuntimeError, match = "smaller than player count"):
        sess.feed({
            "type": "start_kyoku", "bakaze": "E", "dora_marker": "1m", "kyoku": 1,
            "honba": 0, "kyotaku": 0, "oya": 0, "scores": [25000], "tehais": [["?"] * 13],
        })
    # Malformed chi with unknown consumed tiles or non-consecutive sequence must fail fast before mutating state.
    sess.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1m", "kyoku": 1,
        "honba": 0, "kyotaku": 0, "oya": 0, "scores": [25000, 25000, 25000, 25000],
        "tehais": [["1m", "2m", "3m", "4p", "5p", "6p", "1s", "2s", "3s", "7s", "8s", "E", "E"], ["?"] * 13, ["?"] * 13, ["?"] * 13],
    })
    with pytest.raises(RuntimeError, match = "consumed call tile must be known"):
        sess.apply_and_project({"type": "chi", "actor": 1, "target": 0, "pai": "1m", "consumed": ["?", "?"]})
    with pytest.raises(RuntimeError, match = "consecutive suit sequence"):
        sess.apply_and_project({"type": "chi", "actor": 1, "target": 0, "pai": "1m", "consumed": ["3m", "4m"]})
    with pytest.raises(RuntimeError, match = "known"):
        sess.apply_and_project({"type": "ankan", "actor": 1, "consumed": ["?", "?", "?", "?"]})
    # Direct distance API rejects malformed packed melds before indexing 34-element arrays.
    zero_hand = np.zeros(34, dtype = np.int32)
    bad_melds = np.array([75 | (63 << 7), 65535, 65535, 65535], dtype = np.uint16)
    with pytest.raises(RuntimeError, match = "packed meld target out of range"):
        lib.riichi_private_distances(zero_hand, bad_melds, meld_count = 1, seat_wind = 0, round_wind = 0, is_3p = False)
    bad_chi = np.array([78 | (8 << 7), 65535, 65535, 65535], dtype = np.uint16)  # 9m as low tile of chi
    with pytest.raises(RuntimeError, match = "packed chi meld sequence"):
        lib.riichi_private_distances(zero_hand, bad_chi, meld_count = 1, seat_wind = 0, round_wind = 0, is_3p = False)


def test_kuikae_after_chi(four_player: MikiriModelHandle) -> None:
    # Kuikae after chi of 123m on 1m (with extra 1m & 4m in hand): both 1m and 4m discards forbidden.
    sess_k = four_player.new_mjai_session(seat = 1, **FOUR_PLAYER_INPUTS)
    sess_k.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "9p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 0, "scores": [25000, 25000, 25000, 25000],
        "tehais": [
            ["?"] * 13,
            ["1m", "2m", "3m", "4m", "5m", "6m", "7p", "8p", "9p", "2s", "3s", "E", "E"],
            ["?"] * 13, ["?"] * 13,
        ],
    })
    sess_k.apply_and_project({"type": "tsumo", "actor": 0, "pai": "?"})
    sess_k.apply_and_project({"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False})
    emitted, _, _, mask_chi = sess_k.apply_and_project({
        "type": "chi", "actor": 1, "target": 0, "pai": "1m", "consumed": ["2m", "3m"],
    })
    assert emitted and mask_chi is not None
    # Row 0 (1m) and Row 3 (4m) TEDASHI must be forbidden (kuikae), while Row 4 (5m) is legal.
    assert mask_chi[0 * 20 + TEDASHI] == 0
    assert mask_chi[3 * 20 + TEDASHI] == 0
    assert mask_chi[4 * 20 + TEDASHI] == 1


def test_no_yaku_open_hand(four_player: MikiriModelHandle) -> None:
    # Open hand without yaku: 123m open + 456m 789p 23s EE completed by 1s (must NOT allow RON or TSUMO).
    sess_y = four_player.new_mjai_session(seat = 1, **FOUR_PLAYER_INPUTS)
    sess_y.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "9p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 0, "scores": [25000, 25000, 25000, 25000],
        "tehais": [
            ["?"] * 13,
            ["2m", "3m", "4m", "5m", "6m", "7p", "8p", "9p", "2s", "3s", "E", "E", "9s"],
            ["?"] * 13, ["?"] * 13,
        ],
    })
    sess_y.apply_and_project({"type": "tsumo", "actor": 0, "pai": "?"})
    sess_y.apply_and_project({"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False})
    sess_y.apply_and_project({"type": "chi", "actor": 1, "target": 0, "pai": "1m", "consumed": ["2m", "3m"]})
    sess_y.apply_and_project({"type": "dahai", "actor": 1, "pai": "9s", "tsumogiri": False})
    # Opponent discards 1s -> structurally complete open hand, NO yaku -> RON (row 18, fam 10) must be 0!
    sess_y.apply_and_project({"type": "tsumo", "actor": 2, "pai": "?"})
    emitted, _, _, mask_ron = sess_y.apply_and_project({"type": "dahai", "actor": 2, "pai": "1s", "tsumogiri": False})
    assert emitted and mask_ron is not None
    assert mask_ron[18 * 20 + RON] == 0
    # Seat 1 draws 1s -> structurally complete open hand, NO yaku -> TSUMO (row 18, fam 9) must be 0!
    sess_y.apply_and_project({"type": "tsumo", "actor": 3, "pai": "?"})
    sess_y.apply_and_project({"type": "dahai", "actor": 3, "pai": "9s", "tsumogiri": False})
    sess_y.apply_and_project({"type": "tsumo", "actor": 0, "pai": "?"})
    sess_y.apply_and_project({"type": "dahai", "actor": 0, "pai": "9s", "tsumogiri": False})
    emitted, _, _, mask_tsumo = sess_y.apply_and_project({"type": "tsumo", "actor": 1, "pai": "1s"})
    assert emitted and mask_tsumo is not None
    assert mask_tsumo[18 * 20 + TSUMO] == 0


def test_riichi_closed_kan_must_preserve_waits(four_player: MikiriModelHandle) -> None:
    # Riichi closed kan wait preservation: 1112345678999m drawing 1m changes waits (511 -> 219) -> KAN forbidden!
    sess_r = four_player.new_mjai_session(seat = 0, **FOUR_PLAYER_INPUTS)
    sess_r.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 0, "scores": [25000, 25000, 25000, 25000],
        "tehais": [
            ["1m", "1m", "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "9m", "9m"],
            ["?"] * 13, ["?"] * 13, ["?"] * 13,
        ],
    })
    sess_r.apply_and_project({"type": "tsumo", "actor": 0, "pai": "9p"})
    sess_r.apply_and_project({"type": "reach", "actor": 0})
    sess_r.apply_and_project({"type": "dahai", "actor": 0, "pai": "9p", "tsumogiri": True})
    sess_r.apply_and_project({"type": "reach_accepted", "actor": 0})
    for opp in (1, 2, 3):
        sess_r.apply_and_project({"type": "tsumo", "actor": opp, "pai": "?"})
        sess_r.apply_and_project({"type": "dahai", "actor": opp, "pai": "9p", "tsumogiri": True})
    emitted, _, _, mask_kan = sess_r.apply_and_project({"type": "tsumo", "actor": 0, "pai": "1m"})
    assert emitted and mask_kan is not None
    # Wait-altering closed kan on 1m (row 0, fam 8) MUST be forbidden, while TSUMO & TSUMOGIRI are legal!
    assert mask_kan[0 * 20 + KAN] == 0
    assert mask_kan[0 * 20 + TSUMO] == 1
    assert mask_kan[0 * 20 + TSUMOGIRI] == 1

    # Contrast: Riichi hand 111m 456p 789p 23s 55s drawing 1m -> waits (1s, 4s) preserved -> KAN IS legal!
    sess_r2 = four_player.new_mjai_session(seat = 0, **FOUR_PLAYER_INPUTS)
    sess_r2.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 0, "scores": [25000, 25000, 25000, 25000],
        "tehais": [
            ["1m", "1m", "1m", "4p", "5p", "6p", "7p", "8p", "9p", "2s", "3s", "5s", "5s"],
            ["?"] * 13, ["?"] * 13, ["?"] * 13,
        ],
    })
    sess_r2.apply_and_project({"type": "tsumo", "actor": 0, "pai": "9p"})
    sess_r2.apply_and_project({"type": "reach", "actor": 0})
    sess_r2.apply_and_project({"type": "dahai", "actor": 0, "pai": "9p", "tsumogiri": True})
    sess_r2.apply_and_project({"type": "reach_accepted", "actor": 0})
    for opp in (1, 2, 3):
        sess_r2.apply_and_project({"type": "tsumo", "actor": opp, "pai": "?"})
        sess_r2.apply_and_project({"type": "dahai", "actor": opp, "pai": "9p", "tsumogiri": True})
    emitted, _, _, mask_kan_ok = sess_r2.apply_and_project({"type": "tsumo", "actor": 0, "pai": "1m"})
    assert emitted and mask_kan_ok is not None
    assert mask_kan_ok[0 * 20 + KAN] == 1


def test_last_seat_double_riichi_and_settlement(four_player: MikiriModelHandle) -> None:
    # Last-seat (seat 3) double riichi & terminal hora/ryukyoku settlement score projection.
    sess_dr = four_player.new_mjai_session(seat = 3, **FOUR_PLAYER_INPUTS)
    sess_dr.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 0, "scores": [25000, 25000, 25000, 25000],
        "tehais": [
            ["?"] * 13, ["?"] * 13, ["?"] * 13,
            ["1m", "2m", "3m", "4p", "5p", "6p", "1s", "2s", "3s", "7s", "8s", "E", "E"],
        ],
    })
    for opp in (0, 1, 2):
        sess_dr.apply_and_project({"type": "tsumo", "actor": opp, "pai": "?"})
        sess_dr.apply_and_project({"type": "dahai", "actor": opp, "pai": "9p", "tsumogiri": True})
    sess_dr.apply_and_project({"type": "tsumo", "actor": 3, "pai": "9p"})
    sess_dr.apply_and_project({"type": "reach", "actor": 3})
    sess_dr.apply_and_project({"type": "dahai", "actor": 3, "pai": "9p", "tsumogiri": True})
    sess_dr.apply_and_project({"type": "reach_accepted", "actor": 3})
    emitted, _, cells_dr, _ = sess_dr.apply_and_project({"type": "tsumo", "actor": 0, "pai": "?"})
    assert emitted and cells_dr is not None
    # Row 34 is viewer's seat token (seat 3); slot 7 is riichi state (0=none, 1=riichi, 2=double_riichi).
    # Verify seat 3's riichi slot equals base_offset + 2 (double riichi!).
    seat_slot7_base = int(cells_dr[35, 7])  # seat 0 has riichi=0, so its cell id IS the slot-7 offset
    assert int(cells_dr[34, 7]) == seat_slot7_base + 2

    # Terminal hora with settlement scores updates seat 3's score & place BEFORE projecting terminal frame.
    emitted, _, cells_end, _ = sess_dr.apply_and_project({
        "type": "hora", "actor": 3, "target": 0, "pai": "6s",
        "scores": [17000, 25000, 25000, 33000],
    })
    assert emitted and cells_end is not None
    # Slot 6 is place (0=1st..3=4th); viewer (seat 3, row 34) has 33000 -> 1st place (offset + 0),
    # while seat 0 (row 35) has 17000 -> 4th place (offset + 3).
    assert int(cells_end[35, 6]) - int(cells_end[34, 6]) == 3
    # Terminal focus is the dealer (seat 0, rel_focus = (0 - 3) % 4 = 1), identical to the preceding
    # tsumo by seat 0 (`cells_dr[38, 7]`), NOT the nondealer winner (seat 3, rel_focus = 0).
    assert int(cells_end[38, 7]) == int(cells_dr[38, 7])


def test_draw_focus_returns_to_dealer(four_player: MikiriModelHandle) -> None:
    # Terminal ryukyoku also sets focus to the dealer (seat 0, rel_focus = 1), even after seat 3 acted.
    sess_ryu = four_player.new_mjai_session(seat = 3, **FOUR_PLAYER_INPUTS)
    sess_ryu.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 0, "scores": [25000, 25000, 25000, 25000],
        "tehais": [["?"] * 13, ["?"] * 13, ["?"] * 13, ["1m", "2m", "3m", "4p", "5p", "6p", "1s", "2s", "3s", "7s", "8s", "E", "E"]],
    })
    _, _, cells_s0, _ = sess_ryu.apply_and_project({"type": "tsumo", "actor": 0, "pai": "?"})
    sess_ryu.apply_and_project({"type": "dahai", "actor": 0, "pai": "9p", "tsumogiri": True})
    sess_ryu.apply_and_project({"type": "tsumo", "actor": 3, "pai": "9p"})
    _, _, cells_ryu, _ = sess_ryu.apply_and_project({
        "type": "ryukyoku", "reason": "exhaustive", "deltas": [0, 0, 0, 0],
    })
    assert cells_s0 is not None and cells_ryu is not None
    assert int(cells_ryu[38, 7]) == int(cells_s0[38, 7])


def test_place_tiebreak_follows_initial_dealer(four_player: MikiriModelHandle) -> None:
    # Nonzero oya derives init_wind from first_dealer = (oya - (kyoku - 1)) % P.
    sess_w1 = four_player.new_mjai_session(seat = 0, **FOUR_PLAYER_INPUTS)
    sess_w1.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 2, "scores": [25000, 25000, 25000, 25000],
        "tehais": [["1m", "2m", "3m", "4p", "5p", "6p", "1s", "2s", "3s", "7s", "8s", "E", "E"], ["?"] * 13, ["?"] * 13, ["?"] * 13],
    })
    _, _, cells_w1, _ = sess_w1.apply_and_project({"type": "tsumo", "actor": 2, "pai": "?"})
    assert cells_w1 is not None
    # With oya=2, kyoku=1 -> first_dealer=2 -> init_wind(seat 2)=0 (1st), init_wind(seat 0)=2 (3rd).
    # Viewer is seat 0 (row 34); seat 2 is rel=2 (row 36); slot 6 is place.
    assert int(cells_w1[34, 6]) - int(cells_w1[36, 6]) == 2
    # East 2 with oya=3, kyoku=2 still has first_dealer = (3 - 1) % 4 = 2 -> identical tie-break order.
    sess_w2 = four_player.new_mjai_session(seat = 0, **FOUR_PLAYER_INPUTS)
    sess_w2.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 2, "honba": 0, "kyotaku": 0,
        "oya": 3, "scores": [25000, 25000, 25000, 25000],
        "tehais": [["1m", "2m", "3m", "4p", "5p", "6p", "1s", "2s", "3s", "7s", "8s", "E", "E"], ["?"] * 13, ["?"] * 13, ["?"] * 13],
    })
    _, _, cells_w2, _ = sess_w2.apply_and_project({"type": "tsumo", "actor": 3, "pai": "?"})
    assert cells_w2 is not None
    assert int(cells_w2[34, 6]) - int(cells_w2[36, 6]) == 2


def test_winner_reveal_does_not_expose_other_hands(four_player: MikiriModelHandle) -> None:
    # Opponent hora reads singular "tehai" and does NOT mark unrevealed opponents shown.
    base_deal_h = {
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 0, "scores": [25000, 25000, 25000, 25000],
        "tehais": [["1m", "2m", "3m", "4p", "5p", "6p", "1s", "2s", "3s", "7s", "8s", "E", "E"], ["?"] * 13, ["?"] * 13, ["?"] * 13],
    }
    sess_h_norev = four_player.new_mjai_session(seat = 0, **FOUR_PLAYER_INPUTS)
    sess_h_norev.apply_and_project(base_deal_h)
    sess_h_norev.apply_and_project({"type": "tsumo", "actor": 0, "pai": "9s"})
    sess_h_norev.apply_and_project({"type": "dahai", "actor": 0, "pai": "9s", "tsumogiri": True})
    _, _, cells_norev, _ = sess_h_norev.apply_and_project({
        "type": "hora", "actor": 1, "target": 0, "pai": "9s", "scores": [17000, 33000, 25000, 25000],
    })
    sess_h_rev = four_player.new_mjai_session(seat = 0, **FOUR_PLAYER_INPUTS)
    sess_h_rev.apply_and_project(base_deal_h)
    sess_h_rev.apply_and_project({"type": "tsumo", "actor": 0, "pai": "9s"})
    sess_h_rev.apply_and_project({"type": "dahai", "actor": 0, "pai": "9s", "tsumogiri": True})
    _, _, cells_rev, _ = sess_h_rev.apply_and_project({
        "type": "hora", "actor": 1, "target": 0, "pai": "9s",
        "tehai": ["1m", "2m", "3m", "4p", "5p", "6p", "1s", "2s", "3s", "7s", "8s", "W", "W"],
        "scores": [17000, 33000, 25000, 25000],
    })
    assert cells_norev is not None and cells_rev is not None
    # Unrevealed opponent hora leaves seat 1 (row 35) reveal-kind identical to seat 2 (row 36, unrevealed).
    # Revealed singular tehai sets seat 1's reveal-kind (last populated seat slot) to win_end (+1)
    # and changes tile row 0 (1m) revealed/unseen counts.
    reveal_col = int(np.where(cells_rev[35] >= 0)[0][-1])
    assert int(cells_norev[35, reveal_col]) == int(cells_norev[36, reveal_col])
    assert int(cells_rev[35, reveal_col]) == int(cells_rev[36, reveal_col]) + 1
    assert not np.array_equal(cells_rev[0], cells_norev[0])


def test_ron_on_kita_requires_yaku(three_player: MikiriModelHandle) -> None:
    # 3P row index of North (tile_type 30): 27 non-man-2..8 tiles -> 2 (1m,9m) + 9 (p) + 9 (s) + 3 (E,S,W) = 23.
    north_row_3p = 23
    # Open 111p meld + 456p 789s 123s N waiting on N -> structurally complete but NO yaku!
    sess_k_noyaku = three_player.new_mjai_session(seat = 0, **THREE_PLAYER_INPUTS)
    sess_k_noyaku.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 1, "scores": [35000, 35000, 35000],
        "tehais": [
            ["1p", "1p", "4p", "5p", "6p", "7s", "8s", "9s", "1s", "2s", "3s", "N", "9m"],
            ["?"] * 13, ["?"] * 13,
        ],
    })
    sess_k_noyaku.apply_and_project({"type": "tsumo", "actor": 1, "pai": "?"})
    sess_k_noyaku.apply_and_project({"type": "dahai", "actor": 1, "pai": "1p", "tsumogiri": True})
    sess_k_noyaku.apply_and_project({"type": "pon", "actor": 0, "target": 1, "pai": "1p", "consumed": ["1p", "1p"]})
    sess_k_noyaku.apply_and_project({"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": False})
    sess_k_noyaku.apply_and_project({"type": "tsumo", "actor": 1, "pai": "?"})
    emitted, _, _, mask_kita_noyaku = sess_k_noyaku.apply_and_project({"type": "kita", "actor": 1, "pai": "N"})
    assert emitted and mask_kita_noyaku is not None
    assert mask_kita_noyaku[north_row_3p * 15 + RON] == 0

    # Contrast: open PPP (Yakuhai) + 456p 789s 123s N waiting on N -> HAS yaku -> RON on kita IS legal!
    sess_k_yaku = three_player.new_mjai_session(seat = 0, **THREE_PLAYER_INPUTS)
    sess_k_yaku.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 1, "scores": [35000, 35000, 35000],
        "tehais": [
            ["P", "P", "4p", "5p", "6p", "7s", "8s", "9s", "1s", "2s", "3s", "N", "9m"],
            ["?"] * 13, ["?"] * 13,
        ],
    })
    sess_k_yaku.apply_and_project({"type": "tsumo", "actor": 1, "pai": "?"})
    sess_k_yaku.apply_and_project({"type": "dahai", "actor": 1, "pai": "P", "tsumogiri": True})
    sess_k_yaku.apply_and_project({"type": "pon", "actor": 0, "target": 1, "pai": "P", "consumed": ["P", "P"]})
    sess_k_yaku.apply_and_project({"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": False})
    sess_k_yaku.apply_and_project({"type": "tsumo", "actor": 1, "pai": "?"})
    emitted, _, _, mask_kita_yaku = sess_k_yaku.apply_and_project({"type": "kita", "actor": 1, "pai": "N"})
    assert emitted and mask_kita_yaku is not None
    assert mask_kita_yaku[north_row_3p * 15 + RON] == 1


def test_pon_clears_temporary_furiten(four_player: MikiriModelHandle) -> None:
    # Temporary pass furiten is cleared when the viewer starts their turn via chi/pon/daiminkan.
    sess_fp = four_player.new_mjai_session(seat = 1, **FOUR_PLAYER_INPUTS)
    sess_fp.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "9p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 0, "scores": [25000, 25000, 25000, 25000],
        "tehais": [
            ["?"] * 13,
            ["2m", "3m", "4m", "5m", "6m", "4p", "5p", "6p", "2s", "3s", "4s", "P", "P"],
            ["?"] * 13, ["?"] * 13,
        ],
    })
    # Seat 0 discards 1m (completes seat 1's hand 123m 456m 456p 234s PP) -> seat 1 passes -> furiten_by_pass = True!
    sess_fp.apply_and_project({"type": "tsumo", "actor": 0, "pai": "?"})
    sess_fp.apply_and_project({"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": True})
    # Seat 2 discards P -> seat 1 calls pon on P (starts seat 1's turn -> MUST clear furiten_by_pass!) and discards 2m.
    sess_fp.apply_and_project({"type": "tsumo", "actor": 2, "pai": "?"})
    sess_fp.apply_and_project({"type": "dahai", "actor": 2, "pai": "P", "tsumogiri": True})
    sess_fp.apply_and_project({"type": "pon", "actor": 1, "target": 2, "pai": "P", "consumed": ["P", "P"]})
    sess_fp.apply_and_project({"type": "dahai", "actor": 1, "pai": "2m", "tsumogiri": False})
    # Seat 3 discards 3m (wait for open PPP + 456m 456p 234s + 3m tanki, has Yakuhai P!) -> RON MUST be legal!
    sess_fp.apply_and_project({"type": "tsumo", "actor": 3, "pai": "?"})
    emitted, _, _, mask_after_pon = sess_fp.apply_and_project({"type": "dahai", "actor": 3, "pai": "3m", "tsumogiri": True})
    assert emitted and mask_after_pon is not None
    assert mask_after_pon[2 * 20 + RON] == 1


def test_double_ron_keeps_winning_tile(four_player: MikiriModelHandle) -> None:
    # Consecutive double-ron hora events without `pai` preserve won_tile across both terminal frames.
    sess_dron = four_player.new_mjai_session(seat = 0, **FOUR_PLAYER_INPUTS)
    sess_dron.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "9p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 0, "scores": [25000, 25000, 25000, 25000],
        "tehais": [["1m", "2m", "3m", "4p", "5p", "6p", "1s", "2s", "3s", "7s", "8s", "E", "E"], ["?"] * 13, ["?"] * 13, ["?"] * 13],
    })
    sess_dron.apply_and_project({"type": "tsumo", "actor": 0, "pai": "3m"})
    sess_dron.apply_and_project({"type": "dahai", "actor": 0, "pai": "3m", "tsumogiri": True})
    _, _, cells_ron1, _ = sess_dron.apply_and_project({
        "type": "hora", "actor": 1, "target": 0, "deltas": [-2000, 2000, 0, 0],
    })
    _, _, cells_ron2, _ = sess_dron.apply_and_project({
        "type": "hora", "actor": 2, "target": 0, "deltas": [-2000, 0, 2000, 0],
    })
    assert cells_ron1 is not None and cells_ron2 is not None
    # Row 2 (3m) carries the won_tile indicator; it must remain identical on the second consecutive ron
    # and differ from a terminal frame where a different tile (4m) was the winning tile.
    assert np.array_equal(cells_ron1[2], cells_ron2[2])
    sess_dron_other = four_player.new_mjai_session(seat = 0, **FOUR_PLAYER_INPUTS)
    sess_dron_other.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "9p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 0, "scores": [25000, 25000, 25000, 25000],
        "tehais": [["1m", "2m", "3m", "4p", "5p", "6p", "1s", "2s", "3s", "7s", "8s", "E", "E"], ["?"] * 13, ["?"] * 13, ["?"] * 13],
    })
    sess_dron_other.apply_and_project({"type": "tsumo", "actor": 0, "pai": "3m"})
    sess_dron_other.apply_and_project({"type": "dahai", "actor": 0, "pai": "3m", "tsumogiri": True})
    _, _, cells_ron_other, _ = sess_dron_other.apply_and_project({
        "type": "hora", "actor": 2, "target": 0, "pai": "4m", "deltas": [-2000, 0, 2000, 0],
    })
    assert cells_ron_other is not None
    assert not np.array_equal(cells_ron2[2], cells_ron_other[2])


def play_draws(session: MikiriMjaiSession, viewer: int, first: int, count: int) -> None:
    # Reserve 1m and 9m for the kans and avoid both 1s and 4s waits.
    tiles = [f"{rank}{suit}" for suit, ranks in (
        ("m", "2345678"), ("p", "123456789"), ("s", "2356789"),
    ) for rank in ranks]
    wall = (tiles + list("ESWNPFC")) * 2 + ["2m", "3m", "4m", "6m", "7m", "8m", "2p", "3p"]
    for turn in range(count):
        actor = (first + turn) % 4
        tile = wall[turn]
        session.apply_and_project({"type": "tsumo", "actor": actor, "pai": tile if actor == viewer else "?"})
        session.apply_and_project({"type": "dahai", "actor": actor, "pai": tile, "tsumogiri": True})


def test_rinshan_is_not_haitei(four_player: MikiriModelHandle) -> None:
    # Replacement (rinshan) draw exhausting the live wall keeps is_haitei == False (slot 9 of register row 38).
    sess_rin = four_player.new_mjai_session(seat = 0, **FOUR_PLAYER_INPUTS)
    sess_rin.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "9p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 0, "scores": [25000, 25000, 25000, 25000],
        "tehais": [["1m", "1m", "1m", "2p", "3p", "4p", "5p", "6p", "7p", "1s", "2s", "3s", "E"], ["?"] * 13, ["?"] * 13, ["?"] * 13],
    })
    play_draws(sess_rin, viewer = 0, first = 0, count = 68)
    _, _, cells_normal, _ = sess_rin.apply_and_project({"type": "tsumo", "actor": 0, "pai": "1m"})
    sess_rin.apply_and_project({"type": "ankan", "actor": 0, "consumed": ["1m", "1m", "1m", "1m"]})
    _, _, cells_rinshan, _ = sess_rin.apply_and_project({"type": "tsumo", "actor": 0, "pai": "9s"})
    assert cells_normal is not None and cells_rinshan is not None
    # Register row 38 slot 9 is is_haitei (0=false, 1=true): rinshan draw MUST match non-haitei base!
    assert int(cells_rinshan[38, 9]) == int(cells_normal[38, 9])


def test_last_discard_after_rinshan_allows_houtei(four_player: MikiriModelHandle) -> None:
    # Final discard after a wall-exhausting rinshan draw still supplies Houtei RON!
    sess_houtei = four_player.new_mjai_session(seat = 1, **FOUR_PLAYER_INPUTS)
    sess_houtei.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "9p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 3, "scores": [25000, 25000, 25000, 25000],
        "tehais": [
            ["?"] * 13,
            ["2m", "3m", "4m", "5m", "6m", "7p", "8p", "9p", "2s", "3s", "E", "E", "9s"],
            ["?"] * 13, ["?"] * 13,
        ],
    })
    sess_houtei.apply_and_project({"type": "tsumo", "actor": 3, "pai": "?"})
    sess_houtei.apply_and_project({"type": "dahai", "actor": 3, "pai": "W", "tsumogiri": True})
    sess_houtei.apply_and_project({"type": "tsumo", "actor": 0, "pai": "?"})
    sess_houtei.apply_and_project({"type": "dahai", "actor": 0, "pai": "1m", "tsumogiri": False})
    sess_houtei.apply_and_project({"type": "chi", "actor": 1, "target": 0, "pai": "1m", "consumed": ["2m", "3m"]})
    sess_houtei.apply_and_project({"type": "dahai", "actor": 1, "pai": "9s", "tsumogiri": False})
    play_draws(sess_houtei, viewer = 1, first = 2, count = 66)
    sess_houtei.apply_and_project({"type": "tsumo", "actor": 0, "pai": "?"})
    sess_houtei.apply_and_project({"type": "ankan", "actor": 0, "consumed": ["9m", "9m", "9m", "9m"]})
    sess_houtei.apply_and_project({"type": "tsumo", "actor": 0, "pai": "?"})
    emitted, _, _, mask_houtei = sess_houtei.apply_and_project({"type": "dahai", "actor": 0, "pai": "1s", "tsumogiri": True})
    assert emitted and mask_houtei is not None
    assert mask_houtei[18 * 20 + RON] == 1


def test_kita_without_yaku_sets_temporary_furiten(three_player: MikiriModelHandle) -> None:
    # A North extraction that completes the hand without yaku blocks ron until the next draw.
    sess_kf = three_player.new_mjai_session(seat = 0, **THREE_PLAYER_INPUTS)
    sess_kf.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 0, "scores": [35000, 35000, 35000],
        "tehais": [
            ["1p", "2p", "3p", "4p", "5p", "6p", "1s", "2s", "3s", "N", "N", "E", "E"],
            ["?"] * 13, ["?"] * 13,
        ],
    })
    sess_kf.apply_and_project({"type": "tsumo", "actor": 0, "pai": "9m"})
    sess_kf.apply_and_project({"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": True})
    sess_kf.apply_and_project({"type": "tsumo", "actor": 1, "pai": "?"})
    # Seat 1 extracts North (completes seat 0's hand with NO yaku -> sets furiten_by_pass = True).
    sess_kf.apply_and_project({"type": "kita", "actor": 1, "pai": "N"})
    sess_kf.apply_and_project({"type": "tsumo", "actor": 1, "pai": "?"})
    # Seat 1 discards East (would have seat-wind Yakuhai, but blocked by temporary furiten from no-yaku North!).
    emitted, _, _, mask_e_ron = sess_kf.apply_and_project({"type": "dahai", "actor": 1, "pai": "E", "tsumogiri": True})
    assert emitted and mask_e_ron is not None
    # 3P row index of East (tile_type 27): 2 (1m,9m) + 9 (p) + 9 (s) = 20.
    assert mask_e_ron[20 * 15 + RON] == 0


def test_kita_preserves_ippatsu_until_replacement(three_player: MikiriModelHandle) -> None:
    # Kita preserves ippatsu during claim window, then clears it on the replacement draw.
    sess_ki = three_player.new_mjai_session(seat = 0, **THREE_PLAYER_INPUTS)
    sess_ki.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 0, "scores": [35000, 35000, 35000],
        "tehais": [
            ["1p", "2p", "3p", "4p", "5p", "6p", "1s", "2s", "3s", "7s", "8s", "E", "E"],
            ["?"] * 13, ["?"] * 13,
        ],
    })
    sess_ki.apply_and_project({"type": "tsumo", "actor": 0, "pai": "9m"})
    sess_ki.apply_and_project({"type": "reach", "actor": 0})
    sess_ki.apply_and_project({"type": "dahai", "actor": 0, "pai": "9m", "tsumogiri": True})
    sess_ki.apply_and_project({"type": "reach_accepted", "actor": 0})
    _, _, cells_pre_kita, _ = sess_ki.apply_and_project({"type": "tsumo", "actor": 1, "pai": "?"})
    _, _, cells_kita_win, _ = sess_ki.apply_and_project({"type": "kita", "actor": 1, "pai": "N"})
    _, _, cells_kita_repl, _ = sess_ki.apply_and_project({"type": "tsumo", "actor": 1, "pai": "?"})
    assert cells_pre_kita is not None and cells_kita_win is not None and cells_kita_repl is not None
    # In 3P, viewer seat row is 27; slot 9 is ippatsu (preserved in Kita claim window, cleared on replacement draw).
    assert int(cells_kita_win[27, 9]) == int(cells_pre_kita[27, 9])
    assert int(cells_kita_repl[27, 9]) == int(cells_pre_kita[27, 9]) - 1


def test_kan_preserves_ippatsu_and_win_clears_sticks(four_player: MikiriModelHandle) -> None:
    # Kan preserves ippatsu during the chankan claim window until replacement draw, and hora clears kyotaku.
    sess_kan_ip = four_player.new_mjai_session(seat = 0, **FOUR_PLAYER_INPUTS)
    sess_kan_ip.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 1,
        "oya": 0, "scores": [25000, 25000, 25000, 25000],
        "tehais": [
            ["1m", "2m", "3m", "4p", "5p", "6p", "1s", "2s", "3s", "7s", "8s", "E", "E"],
            ["?"] * 13, ["?"] * 13, ["?"] * 13,
        ],
    })
    sess_kan_ip.apply_and_project({"type": "tsumo", "actor": 0, "pai": "9p"})
    sess_kan_ip.apply_and_project({"type": "reach", "actor": 0})
    sess_kan_ip.apply_and_project({"type": "dahai", "actor": 0, "pai": "9p", "tsumogiri": True})
    sess_kan_ip.apply_and_project({"type": "reach_accepted", "actor": 0})
    _, _, cells_pre_kan, _ = sess_kan_ip.apply_and_project({"type": "tsumo", "actor": 1, "pai": "?"})
    _, _, cells_kan_win, _ = sess_kan_ip.apply_and_project({"type": "ankan", "actor": 1, "consumed": ["9m", "9m", "9m", "9m"]})
    _, _, cells_kan_repl, _ = sess_kan_ip.apply_and_project({"type": "tsumo", "actor": 1, "pai": "?"})
    assert cells_pre_kan is not None and cells_kan_win is not None and cells_kan_repl is not None
    # In 4P, viewer seat row is 34; slot 9 is ippatsu.
    assert int(cells_kan_win[34, 9]) == int(cells_pre_kan[34, 9])
    assert int(cells_kan_repl[34, 9]) == int(cells_pre_kan[34, 9]) - 1
    # Hora awards kyotaku (register row 38 slot 3 resets from 2 down to 0).
    _, _, cells_hora_k, _ = sess_kan_ip.apply_and_project({
        "type": "hora", "actor": 1, "target": 1, "pai": "9s", "scores": [24000, 28000, 25000, 25000],
    })
    assert cells_hora_k is not None
    assert int(cells_kan_repl[38, 3]) - int(cells_hora_k[38, 3]) == 2


def test_four_kans_suppress_calls(four_player: MikiriModelHandle) -> None:
    sess_4k = four_player.new_mjai_session(seat = 0, **FOUR_PLAYER_INPUTS)
    sess_4k.apply_and_project({
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 1, "scores": [25000, 25000, 25000, 25000],
        "tehais": [
            ["1m", "2m", "3m", "4p", "5p", "6p", "1s", "2s", "3s", "7s", "8s", "E", "E"],
            ["?"] * 13, ["?"] * 13, ["?"] * 13,
        ],
    })
    sess_4k.apply_and_project({"type": "tsumo", "actor": 1, "pai": "?"})
    sess_4k.apply_and_project({"type": "ankan", "actor": 1, "consumed": ["9m", "9m", "9m", "9m"]})
    sess_4k.apply_and_project({"type": "tsumo", "actor": 1, "pai": "?"})
    sess_4k.apply_and_project({"type": "ankan", "actor": 1, "consumed": ["9p", "9p", "9p", "9p"]})
    sess_4k.apply_and_project({"type": "tsumo", "actor": 1, "pai": "?"})
    sess_4k.apply_and_project({"type": "dahai", "actor": 1, "pai": "W", "tsumogiri": True})
    sess_4k.apply_and_project({"type": "tsumo", "actor": 2, "pai": "?"})
    sess_4k.apply_and_project({"type": "ankan", "actor": 2, "consumed": ["9s", "9s", "9s", "9s"]})
    sess_4k.apply_and_project({"type": "tsumo", "actor": 2, "pai": "?"})
    sess_4k.apply_and_project({"type": "ankan", "actor": 2, "consumed": ["N", "N", "N", "N"]})
    sess_4k.apply_and_project({"type": "tsumo", "actor": 2, "pai": "?"})
    # Seat 2 discards East after 4th split kan -> PON (row 27, fam 11) MUST be suppressed!
    emitted, _, _, mask_4k = sess_4k.apply_and_project({"type": "dahai", "actor": 2, "pai": "E", "tsumogiri": True})
    assert emitted and mask_4k is not None
    assert mask_4k[27 * 20 + PON] == 0


def test_added_kan_preserves_red_tiles(four_player: MikiriModelHandle) -> None:
    # Kakan candidate JSON carries the 3 upgraded pon tiles (including red 5m) in `consumed`.
    sess_kak = four_player.new_mjai_session(seat = 0, top_k = 32, **FOUR_PLAYER_INPUTS)
    sess_kak.feed([
        {
            "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 0,
            "oya": 1, "scores": [25000, 25000, 25000, 25000],
            "tehais": [
                ["5mr", "5m", "1p", "2p", "3p", "4p", "6p", "7p", "1s", "2s", "3s", "E", "W"],
                ["?"] * 13, ["?"] * 13, ["?"] * 13,
            ],
        },
        {"type": "tsumo", "actor": 1, "pai": "?"},
        {"type": "dahai", "actor": 1, "pai": "5m", "tsumogiri": True},
        {"type": "pon", "actor": 0, "target": 1, "pai": "5m", "consumed": ["5mr", "5m"]},
        {"type": "dahai", "actor": 0, "pai": "W", "tsumogiri": False},
        {"type": "tsumo", "actor": 1, "pai": "?"},
        {"type": "dahai", "actor": 1, "pai": "W", "tsumogiri": True},
        {"type": "tsumo", "actor": 2, "pai": "?"},
        {"type": "dahai", "actor": 2, "pai": "W", "tsumogiri": True},
        {"type": "tsumo", "actor": 3, "pai": "?"},
        {"type": "dahai", "actor": 3, "pai": "W", "tsumogiri": True},
    ])
    res_kak = sess_kak.feed({"type": "tsumo", "actor": 0, "pai": "5m"})
    kakan_cands = [c for c in res_kak["top_k"] if c["mjai"] and c["mjai"].get("type") == "kakan"]
    assert len(kakan_cands) == 1
    assert kakan_cands[0]["mjai"]["pai"] == "5m"
    assert sorted(kakan_cands[0]["mjai"]["consumed"]) == ["5m", "5m", "5mr"]


def test_unknown_private_tiles_leave_decision_unjudged(four_player: MikiriModelHandle) -> None:
    # Unknown ("?") tiles in viewer's private hand leave decisions unjudged (never fabricated forced-discard).
    sess_unk = four_player.new_mjai_session(seat = 0, **FOUR_PLAYER_INPUTS)
    res_unk = sess_unk.feed([
        {
            "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 0,
            "oya": 0, "scores": [25000, 25000, 25000, 25000],
            "tehais": [["?"] * 13, ["?"] * 13, ["?"] * 13, ["?"] * 13],
        },
        {"type": "tsumo", "actor": 0, "pai": "1m"},
    ])
    assert res_unk["acted"] is False
    assert res_unk["frames_consumed"] == 0
    assert res_unk["reply"] is None
    emitted_unk, _, _, _ = sess_unk.apply_and_project({"type": "tsumo", "actor": 0, "pai": "2m"})
    assert emitted_unk is False


def test_draw_reasons_and_optional_actor(four_player: MikiriModelHandle) -> None:
    opening = {
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 0, "scores": [25000, 25000, 25000, 25000],
        "tehais": [
            ["1m", "9m", "1p", "9p", "1s", "9s", "E", "S", "W", "N", "P", "F", "2m"],
            ["?"] * 13, ["?"] * 13, ["?"] * 13,
        ],
    }

    def run_draw(draw_event: dict) -> np.ndarray:
        sess = four_player.new_mjai_session(seat = 0, **FOUR_PLAYER_INPUTS)
        sess.apply_and_project({"type": "start_game", "game_uuid": "draw-test-uuid"})
        sess.apply_and_project(opening)
        sess.apply_and_project({"type": "tsumo", "actor": 0, "pai": "C"})
        emitted, _, cells, _ = sess.apply_and_project(draw_event)
        assert emitted and cells is not None
        return cells.copy()

    exhaustive_cells = run_draw({"type": "ryukyoku", "reason": "exhaustive_draw", "deltas": [0, 0, 0, 0]})
    for wire_reason, canonical_reason, extra in (
        ("suukansanra", "four_kans", {}),
        ("suukansanra", "four_kans", {"actor": None}),
        ("kyushu_kyuhai", "kyuushu", {"actor": 0}),
        ("nagashimangan", "nagashi", {}),
        ("sanchaho", "three_rons", {}),
        ("sufuurenta", "four_winds", {}),
    ):
        wire_cells = run_draw({"type": "ryukyoku", "reason": wire_reason, "deltas": [0, 0, 0, 0], **extra})
        canonical_cells = run_draw({"type": "ryukyoku", "reason": canonical_reason, "deltas": [0, 0, 0, 0]})
        assert np.array_equal(wire_cells, canonical_cells)
        assert not np.array_equal(wire_cells, exhaustive_cells)

    sess_feed = four_player.new_mjai_session(seat = 0, **FOUR_PLAYER_INPUTS)
    res = sess_feed.feed([
        {"type": "start_game", "game_uuid": "draw-feed-uuid"},
        opening,
        {"type": "tsumo", "actor": 0, "pai": "C"},
        {"type": "ryukyoku", "reason": "kyushu_kyuhai", "actor": 0, "deltas": [0, 0, 0, 0]},
        {"type": "end_kyoku"},
    ])
    assert res["acted"] is False and res["reply"] is None


def test_session_requires_bot(lib: MikiriLibrary, four_player: MikiriModelHandle) -> None:
    assert lib.bots(3) == ("A", "B", "C")
    assert lib.bots(4) == ("A", "B", "C", "H")
    with pytest.raises(TypeError, match = "bot"):
        four_player.new_mjai_session(seat = 0)
    with pytest.raises(RuntimeError, match = "unknown bot"):
        four_player.new_mjai_session(seat = 0, bot = "unknown")


@pytest.mark.parametrize("players, bot, unit, expected", [
    (3, "A", 10500, (50, -10, -40)),
    (3, "B", 10500, (40, 0, -40)),
    (3, "C", 10500, (40, 10, -50)),
    (4, "A", 10000, (45, 0, -15, -30)),
    (4, "B", 10000, (45, 15, -15, -45)),
    (4, "C", 10000, (30, 15, 0, -45)),
    (4, "H", 10000, (30, 15, 0, -45)),
])
def test_catalog_finish_bonuses(lib: MikiriLibrary, players, bot, unit, expected) -> None:
    scoring = lib.scoring(players, bot)
    assert scoring is not None
    assert scoring.points_per_pt == unit
    assert tuple(points / unit for points in scoring.place_points) == expected


def test_bot_reaches_the_viewer_cells(four_player: MikiriModelHandle) -> None:
    opening = {
        "type": "start_kyoku", "bakaze": "E", "dora_marker": "1p", "kyoku": 1, "honba": 0, "kyotaku": 0,
        "oya": 0, "scores": [25000] * 4,
        "tehais": [
            ["1m", "9m", "1p", "9p", "1s", "9s", "E", "S", "W", "N", "P", "F", "2m"],
            ["?"] * 13, ["?"] * 13, ["?"] * 13,
        ],
    }

    def project(bot: str) -> np.ndarray:
        session = four_player.new_mjai_session(seat = 0, bot = bot)
        session.apply_and_project(opening)
        emitted, _, cells, _ = session.apply_and_project({"type": "tsumo", "actor": 0, "pai": "C"})
        assert emitted and cells is not None
        return cells

    delta = project("A") - project("C")
    assert np.count_nonzero(delta) == 2
    np.testing.assert_array_equal(delta[34, 48:52], [6, 0, -6, 0])


def test_catalog_is_per_engine_and_stable_until_restart(build, lib_path, tmp_path):
    import json
    import shutil

    path = tmp_path / "配置"
    path.mkdir()
    library = shutil.copy(lib_path, path)
    config = path / "mikiri.json"
    bots = json.loads((build / "mikiri.json").read_text())
    bots["3"]["extra"] = [2, 4, 2]
    bots["4"]["B"] = [1, 3, 2, 2]
    bots["4"]["C"] = [1, 3, 2, 0]
    config.write_text(json.dumps(bots))
    engine = MikiriLibrary(library)
    assert engine.bots(3) == ("A", "B", "C", "extra")
    assert engine.bots(4) == ("A", "B", "C", "H")
    scoring = engine.scoring(3, "extra")
    assert scoring.place_points == (70000, 17500, -87500)
    assert scoring.pt(0.5) == pytest.approx(5 / 3)
    scoring = engine.scoring(4, "B")
    assert scoring.place_points == (68750, 43750, -31250, -81250)
    assert scoring.pt(0.3) == 1.0
    assert engine.scoring(4, "C") is None
    config.write_text("{}")
    assert engine.bots(3)[-1] == "extra"
    engine.new_projector(players = 3, seat = 0, east_only = False, bot = "extra").close()
