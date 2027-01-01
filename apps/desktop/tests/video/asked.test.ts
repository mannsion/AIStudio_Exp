import { test } from 'bun:test'
import { askedSize, clipsFor } from '../../src/lib/video/asked.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const same = (got: unknown, want: unknown, what: string) => assert(JSON.stringify(got) === JSON.stringify(want), `${what}: got ${JSON.stringify(got)}, wanted ${JSON.stringify(want)}`)

test('a number of videos is read from digits and words', () => {
  same(askedSize('Lay out 40 videos of the heist').videos, { count: 40, more: false, atMost: false }, '40 videos')
  same(askedSize('I want forty short clips').videos?.count, 40, 'forty short clips')
  same(askedSize('make it twenty-five rows').videos?.count, 25, 'twenty-five rows')
  same(askedSize('a dozen parts please').videos?.count, 12, 'a dozen parts')
  same(askedSize('tell it in 8 separate night scenes').scenes?.count, 8, '8 scenes')
  same(askedSize('12 shots in all').shots?.count, 12, '12 shots')
  same(askedSize('between 10 and 15 videos, 10 to 15 clips').videos?.count, 15, 'the larger of a range')
})

test('more and at most are told apart from a plain number', () => {
  same(askedSize('add 5 more rows after that').videos, { count: 5, more: true, atMost: false }, '5 more rows')
  same(askedSize('another 3 videos').videos, { count: 3, more: true, atMost: false }, 'another 3 videos')
  same(askedSize('up to 40 videos').videos, { count: 40, more: false, atMost: true }, 'up to 40')
  same(askedSize('no more than six scenes').scenes, { count: 6, more: false, atMost: true }, 'no more than six scenes')
})

test('a position is not a number of things', () => {
  same(askedSize('in row 3 she turns; rewrite video 2').videos, null, 'row 3, video 2')
  same(askedSize('scene 4 needs rain, and shot 12 is too dark').scenes, null, 'scene 4')
  same(askedSize('scene 4 needs rain, and shot 12 is too dark').shots, null, 'shot 12')
  same(askedSize('render 3 takes of it').videos, null, 'takes are variations')
  same(askedSize('a cat surfing a wave at sunset').videos, null, 'no number at all')
})

test('words to be spoken never state a size', () => {
  same(askedSize('She says "give me five minutes and 40 videos" and leaves'), { videos: null, scenes: null, shots: null, seconds: null }, 'a quoted line')
  same(askedSize('He shouts “we have 3 scenes left” at her').scenes, null, 'curly quotes')
})

test('the running time of the whole is read, a clip\'s own length is not', () => {
  same(askedSize('a 3 minute film about a lighthouse keeper').seconds, 180, 'a 3 minute film')
  same(askedSize('make a two-minute video of the chase').seconds, 120, 'a two-minute video')
  same(askedSize('a 90-second short').seconds, 90, 'a 90-second short')
  same(askedSize('the video should be about 2 minutes 30 seconds long').seconds, 150, '2 minutes 30 seconds long')
  same(askedSize('make it a minute and a half').seconds, 90, 'a minute and a half')
  same(askedSize('total length: 45 seconds').seconds, 45, 'total length')
  same(askedSize('I want 5 minutes of footage').seconds, 300, '5 minutes of footage')
  same(askedSize('10 second clips, 8 seconds each').seconds, null, 'a clip\'s own length')
  same(askedSize('every video is 10 seconds long').seconds, null, 'every video')
  same(askedSize('after five minutes he comes back and waits two seconds').seconds, null, 'time inside the story')
})

test('clips for a running time count the frames a continuation repeats', () => {
  same(clipsFor(15, 15), 1, 'one clip')
  same(clipsFor(10, 15), 1, 'shorter than a clip')
  // 15 s clips, 22 of 24 frames repeated: each later clip adds about 14.08 s
  same(clipsFor(180, 15), 13, 'three minutes of 15 s clips')
  same(clipsFor(60, 5), 15, 'a minute of 5 s clips')
  same(clipsFor(60, 5, 0), 12, 'a minute of 5 s clips cut, not continued')
  same(clipsFor(0, 15), 1, 'nothing asked')
})

test('a running time is never read from a count of clips or a per-clip length', () => {
  same(askedSize('ten second videos, forty of them').seconds, null, 'ten second videos')
  same(askedSize('the videos are 10 seconds').seconds, null, 'the videos are 10 seconds')
  same(askedSize('shot one is 5 seconds, the film is 2 minutes').seconds, 120, 'the film is 2 minutes')
  same(askedSize('keep the film under 2 minutes').seconds, 120, 'keep the film under 2 minutes')
  same(askedSize('half a minute long').seconds, 30, 'half a minute long')
})

test('a number inside the story, a rate or a few of the things is not a size asked', () => {
  same(askedSize('she films 10 videos of her cat and posts them').videos, null, 'a number inside the story')
  same(askedSize('keep the string going, one row per turn, until the user switches it off').videos, null, 'one row per turn')
  same(askedSize('write it one row at a time').videos, null, 'one row at a time')
  same(askedSize('one clip each, please').videos, null, 'one clip each')
  same(askedSize('redo the first 3 rows and the last 2 scenes').videos, null, 'the first 3 rows')
  same(askedSize('redo the first 3 rows and the last 2 scenes').scenes, null, 'the last 2 scenes')
  same(askedSize('only these 3 scenes').scenes, null, 'these 3 scenes')
})

test('a size asked is read in the ways people ask for one', () => {
  same(askedSize('set up a scratch video about the heist, even if that\'s 40 videos').videos?.count, 40, 'even if that\'s 40 videos')
  same(askedSize('lay out the whole thing as 30 videos').videos?.count, 30, 'as 30 videos')
  same(askedSize('The heist. 24 clips.').videos?.count, 24, 'a number that opens its sentence')
  same(askedSize('a story with 12 scenes').scenes?.count, 12, 'with 12 scenes')
  same(askedSize('split it into six parts').videos?.count, 6, 'into six parts')
  same(askedSize('I need about 20 rows').videos?.count, 20, 'about 20 rows')
  same(askedSize('write the next 5 rows').videos, { count: 5, more: true, atMost: false }, 'the next 5 rows')
  same(askedSize('it should be 16 shots').shots?.count, 16, 'should be 16 shots')
  same(askedSize('give me 8 videos total').videos?.count, 8, '8 videos total')
})

test('make it, make that and make this state a size', () => {
  same(askedSize('make that 20 rows').videos?.count, 20, 'make that 20 rows')
  same(askedSize('make this 9 scenes instead').scenes?.count, 9, 'make this 9 scenes')
  same(askedSize('those 4 clips look wrong').videos, null, 'those 4 clips')
})

test('a number before a singular thing that names the whole is read ("an 8 scene story")', () => {
  same(askedSize('Make an 8 scene story about two thieves, 3 minutes long.'), { videos: null, scenes: { count: 8, more: false, atMost: false }, shots: null, seconds: 180 }, 'an 8 scene story, 3 minutes long')
  same(askedSize('a 40 video string about the heist').videos?.count, 40, 'a 40 video string')
})
