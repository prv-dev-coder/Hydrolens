import { useEffect, useRef, useState } from "react";

export const INTRO_SESSION_KEY = "hydrolens-intro-shown";
const INTRO_VIDEO_URL = "/hydrolens-intro.mp4";

interface IntroVideoOverlayProps {
  isClosing: boolean;
  onClose: () => void;
}

export function shouldShowIntroOnLoad(): boolean {
  if (typeof window === "undefined") return false;

  const prefersReducedMotion =
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (prefersReducedMotion) return false;

  try {
    return window.sessionStorage.getItem(INTRO_SESSION_KEY) !== "true";
  } catch {
    return true;
  }
}

export function IntroVideoOverlay({
  isClosing,
  onClose,
}: IntroVideoOverlayProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const skipButtonRef = useRef<HTMLButtonElement>(null);
  const [isMuted, setIsMuted] = useState(false);
  const [needsSoundTap, setNeedsSoundTap] = useState(false);
  const [playbackBlocked, setPlaybackBlocked] = useState(false);
  const [mediaError, setMediaError] = useState(false);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    let active = true;
    skipButtonRef.current?.focus();
    video.muted = false;
    setIsMuted(false);

    const attemptSoundAutoplay = async () => {
      try {
        await video.play();
        if (active) setPlaybackBlocked(false);
      } catch {
        if (!active) return;
        video.muted = true;
        setIsMuted(true);
        setNeedsSoundTap(true);
        try {
          await video.play();
          if (active) setPlaybackBlocked(false);
        } catch {
          if (active) setPlaybackBlocked(true);
        }
      }
    };

    void attemptSoundAutoplay();
    return () => {
      active = false;
      video.pause();
    };
  }, []);

  async function enableSound() {
    const video = videoRef.current;
    if (!video) return;

    video.muted = false;
    try {
      await video.play();
      setIsMuted(false);
      setNeedsSoundTap(false);
      setPlaybackBlocked(false);
    } catch {
      video.muted = true;
      setIsMuted(true);
      setNeedsSoundTap(true);
      setPlaybackBlocked(true);
    }
  }

  async function toggleMute() {
    const video = videoRef.current;
    if (!video) return;

    if (video.muted) {
      await enableSound();
      return;
    }

    video.muted = true;
    setIsMuted(true);
    setNeedsSoundTap(false);
  }

  function finishIntro() {
    videoRef.current?.pause();
    onClose();
  }

  return (
    <div
      className={`intro-overlay${isClosing ? " is-closing" : ""}`}
      role="dialog"
      aria-modal="true"
      aria-labelledby="intro-title"
    >
      <video
        ref={videoRef}
        className="intro-video"
        src={INTRO_VIDEO_URL}
        autoPlay
        playsInline
        preload="auto"
        aria-label="HydroLens introduction video"
        onEnded={finishIntro}
        onError={() => setMediaError(true)}
      />
      <div className="intro-shade" />

      <header className="intro-header">
        <div className="intro-brand">
          <img src="/hydrolens-logo.png" alt="" />
          <div>
            <h1 id="intro-title">HydroLens</h1>
            <p>GROUNDWATER INTELLIGENCE PLATFORM</p>
          </div>
        </div>
        <button
          ref={skipButtonRef}
          type="button"
          className="intro-skip-button"
          onClick={finishIntro}
        >
          Skip Intro
          <span aria-hidden="true">→</span>
        </button>
      </header>

      <div className="intro-footer">
        <div className="intro-caption">
          <span className="intro-kicker">Spatial insight. Grounded in data.</span>
          <p>Explore synthetic groundwater forecasts by location.</p>
          <p className="intro-disclosure">
            Synthetic demo. Values are arbitrary index units—not measured or
            calibrated groundwater—and must not guide real-world decisions.
          </p>
        </div>
        <div className="intro-controls">
          {mediaError ? (
            <p className="intro-playback-message" role="alert">
              The introduction video could not be loaded. Skip to open HydroLens.
            </p>
          ) : (
            <>
              {playbackBlocked && (
                <p className="intro-playback-message" role="status">
                  Autoplay was blocked. Tap below to start with sound.
                </p>
              )}
              {needsSoundTap && (
                <button
                  type="button"
                  className="intro-sound-prompt"
                  onClick={() => void enableSound()}
                >
                  Tap to enable sound
                </button>
              )}
              <button
                type="button"
                className="intro-audio-button"
                onClick={() => void toggleMute()}
                aria-label={isMuted ? "Unmute intro video" : "Mute intro video"}
              >
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M11 5 6 9H3v6h3l5 4z" />
                  {isMuted ? (
                    <path d="m16 9 5 6m0-6-5 6" />
                  ) : (
                    <>
                      <path d="M15 9a4 4 0 0 1 0 6" />
                      <path d="M17.5 6.5a8 8 0 0 1 0 11" />
                    </>
                  )}
                </svg>
                {isMuted ? "Unmute" : "Mute"}
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
