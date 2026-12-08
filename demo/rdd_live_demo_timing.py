"""Run the existing RDD demo and keep the timing components for its trial CSV."""

from rdd_latency import make_trial


def make_timed_trial(args, results, warnings, acknowledgements):
    row = make_trial(args, results, warnings, acknowledgements)
    first = args.first_visible_frame
    row.update(
        timing_warning_frame="",
        reference_to_warning_s="",
        before_visible_warning_frames=" ".join(
            str(frame) for frame in sorted(w[0] for w in warnings.values() if w[0] < first)
        ),
        trigger_to_send_ms="",
        ack_rtt_ms="",
        rear_display_ms="",
        transfer_display_est_ms="",
        system_est_ms="",
    )
    # Use exactly the warning selected by the original trial report, even when
    # the same object triggers another warning after a detection gap. If no
    # eligible ACK arrived, we can still time the first eligible send.
    for key, (frame, arrival_ns, sent_ns, _) in warnings.items():
        if frame < first:
            continue
        if row["result"] == "displayed" and (frame != row["warning_frame"] or key not in acknowledgements):
            continue
        proc_ms = (sent_ns - arrival_ns) / 1e6
        row["timing_warning_frame"] = frame
        row["reference_to_warning_s"] = round((frame - first) / results[-1], 6)
        row["trigger_to_send_ms"] = round(proc_ms, 3)
        if key not in acknowledgements:
            break
        ack_ns, received_ns, displayed_ns = acknowledgements[key]
        rtt_ms = (ack_ns - sent_ns) / 1e6
        row["ack_rtt_ms"] = round(rtt_ms, 3)
        row["rear_display_ms"] = round((displayed_ns - received_ns) / 1e6, 3)
        if args.rear_host is not None:
            # Team convention. This RTT includes the receiver's display update.
            row["transfer_display_est_ms"] = round(rtt_ms / 2, 3)
            row["system_est_ms"] = round(proc_ms + rtt_ms / 2, 3)
        break
    return row


if __name__ == "__main__":
    import rdd_live_demo_winfix as demo

    demo.make_trial = make_timed_trial
    demo.main()
