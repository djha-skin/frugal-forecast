(asdf:defsystem "frugal-forecast"
  :description "CPU-frugal scientific forecasting: explicit recurrent graphs and Lamarckian evolution."
  :version "0.1.0"
  :depends-on ("statistics" "num-utils" "yason")
  :serial t
  :components ((:file "lisp/package") (:file "lisp/data")
               (:file "lisp/network") (:file "lisp/reservoir")
               (:file "lisp/lineage") (:file "lisp/experiment") (:file "lisp/tests")))

;; Full Lisp-Stat is available for an interactive analysis/visualization REPL.
(asdf:defsystem "frugal-forecast/workbench"
  :description "Frugal forecast with full Lisp-Stat interactive environment."
  :depends-on ("frugal-forecast" "lisp-stat"))
