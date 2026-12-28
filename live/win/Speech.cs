using System;
using System.Speech.Recognition;
using System.Threading.Tasks;
using System.Windows.Threading;

namespace FlashCUA {
    // Local dictation. No audio leaves the PC. Device start and shutdown can
    // block so neither is allowed to delay typing, cancellation or window close.
    internal sealed class Speech {
        readonly Dispatcher ui;
        readonly Func<string, bool> say;
        readonly Action<bool, string> state;
        readonly Action<int> level;
        SpeechRecognitionEngine engine;
        int epoch;
        public Speech(Dispatcher ui, Func<string, bool> say, Action<bool, string> state, Action<int> level) {
            this.ui = ui; this.say = say; this.state = state; this.level = level;
        }

        internal static SpeechRecognitionEngine Dictation() {
            var speech = new SpeechRecognitionEngine();
            try {
                speech.LoadGrammar(new DictationGrammar());
                speech.EndSilenceTimeout = TimeSpan.FromMilliseconds(350);
                speech.EndSilenceTimeoutAmbiguous = TimeSpan.FromMilliseconds(650);
                return speech;
            } catch { speech.Dispose(); throw; }
        }

        public async void On() {
            int id = ++epoch;
            state(true, null);
            try {
                var s = await Task.Run(() => {
                    var e = Dictation();
                    try { e.SetInputToDefaultAudioDevice(); return e; }
                    catch { e.Dispose(); throw; }
                });
                if (epoch != id) { s.Dispose(); return; }
                engine = s;
                s.AudioLevelUpdated += (sender, args) => ui.BeginInvoke(new Action(() => {
                    if (epoch == id) level(args.AudioLevel);
                }));
                s.SpeechRecognized += (sender, args) => ui.BeginInvoke(new Action(() => {
                    if (epoch == id && args.Result.Confidence >= .5) say(args.Result.Text);
                }));
                s.RecognizeCompleted += (sender, args) => ui.BeginInvoke(new Action(() => {
                    if (epoch == id) Off("The microphone stopped. Click the mic to try again.");
                }));
                s.RecognizeAsync(RecognizeMode.Multiple);
            } catch (Exception e) {
                if (epoch == id) Off("Microphone unavailable. " + e.Message + " You can still type.");
            }
        }

        public void Off(string problem = null) {
            ++epoch;
            var old = engine;
            engine = null;
            state(false, problem);
            if (old != null) Task.Run(() => {
                try { old.RecognizeAsyncCancel(); }
                catch (InvalidOperationException) { }
                finally { old.Dispose(); }
            });
        }
    }
}
