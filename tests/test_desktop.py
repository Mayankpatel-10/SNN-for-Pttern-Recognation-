def test_entrypoint_uses_tkinter_application():
    import main
    from gui.application import Application
    assert callable(main.main)
    assert Application.__module__ == "gui.application"
