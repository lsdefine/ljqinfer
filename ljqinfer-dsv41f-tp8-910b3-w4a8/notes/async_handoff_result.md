# The hand-off stopped making decode wait

A closure used to land on the decode host 0.5-1.0s after prefill finished it.
The measurements below are from six requests fired at once, before and after.

| what the decode host measures | before | after |
| --- | --- | --- |
| `wire` (its HCCL recv sat blocked) | 0.46-1.03s | 0.000 |
| `adopt` (its main loop was held) | 0.38-0.44s | 0.009-0.011 |
| `install` | - | 0.011-0.013 |
| six concurrent requests | all HTTP 400 | 6/6, 120 tokens each |

The stall was never the fabric: 73MB crosses in 0.020s (12.7GB/s). It was that
both hosts drove the fabric from the thread that also runs the model, so a
closure could only move when the prefill host happened to be between batches.
The receive now posts and returns, and the main loop harvests it later; `wire`
is 0.000 because nothing waits on the wire any more.

## One closure at a time, because HCCL says so

HCCL Send/Recv carry no tag. On one communicator they pair strictly in call
order. The first asynchronous version posted the receives for six closures up
front, so `rid=1`'s header receive paired with `rid=0`'s first leaf and read a
length of 4189038573726737019 bytes. Every request failed with HTTP 400.

`FABRIC_DEPTH = 1` is therefore a protocol requirement, not a tuning knob:
closures queue and cross one at a time. A closure crosses in 0.02s, so the
queue is not the cost. Going wider needs a pool of communicators, one channel
per closure in flight -- not a bigger depth on the one channel.

## A stray control message is not worth the service

The prefill host used to raise on a control message for a row it no longer
knew, which killed all eight ranks. One late `ready` for an abandoned row took
down the whole engine. It now prints `[pd] stray` and keeps serving.

## What the numbers do not say

TTFT for six at once is 0.417/1.449/2.146s (min/median/max). The spread is the
prefill host working through six prompts one after another -- the shape of one
P node, not a stall in the hand-off. Only a second prefill host moves it.
